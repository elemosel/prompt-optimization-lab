import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from openai import APIConnectionError, APIStatusError, OpenAI

MORPHEUS_BASE_URL = "https://morpheus.cit.tum.de/api/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemma-4-31B-it"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
SCORER_MAX_TOKENS = 10
OPTIMIZER_MAX_TOKENS = 1024


class EmptyCompletionError(RuntimeError):
    pass


@dataclass
class Usage:
    requests: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    latency_sum: float = 0.0
    errors: dict = field(default_factory=dict)
    providers: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "retries": self.retries,
            "mean_latency_s": self.latency_sum / self.requests if self.requests else 0.0,
            "errors": dict(self.errors),
            "providers": dict(self.providers),
        }


class LLMClient:
    def __init__(
        self,
        cache_path: Path,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = MORPHEUS_BASE_URL,
        api_key: str | None = None,
        concurrency: int = 16,
        max_retries: int = 8,
        timeout: float = 180.0,
        extra_body: dict | None = None,
        fallback_extra_body: dict | list[dict] | None = None,
        fallback_after: int = 1,
    ):
        self.model = model
        self.max_retries = max_retries
        self.extra_body = extra_body
        if isinstance(fallback_extra_body, dict):
            fallback_extra_body = [fallback_extra_body]
        self.fallbacks = list(fallback_extra_body or [])
        self.fallback_after = fallback_after
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or os.environ["MORPHEUS_API_KEY"],
            max_retries=0,
            timeout=timeout,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False, timeout=120)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=120000")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS completions ("
            "key TEXT PRIMARY KEY, model TEXT, request TEXT, content TEXT, finish_reason TEXT, "
            "prompt_tokens INTEGER, completion_tokens INTEGER, latency REAL, created REAL)"
        )
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(completions)")}
        if "provider" not in columns:
            self._db.execute("ALTER TABLE completions ADD COLUMN provider TEXT")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS errors (created REAL, model TEXT, role TEXT, status TEXT, attempt INTEGER, target TEXT)"
        )
        self._db.commit()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="llm")
        self.concurrency = concurrency
        self.usage: dict[str, Usage] = {}

    def _usage(self, role: str) -> Usage:
        with self._lock:
            if role not in self.usage:
                self.usage[role] = Usage()
            return self.usage[role]

    def _get(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT content FROM completions WHERE key = ?", (key,)).fetchone()
        return None if row is None else row[0]

    def _put(
        self, key: str, request: dict, content: str, finish_reason: str | None, usage, latency: float, provider: str
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO completions (key, model, request, content, finish_reason, prompt_tokens, "
                "completion_tokens, latency, created, provider) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    self.model,
                    json.dumps(request, ensure_ascii=False),
                    content,
                    finish_reason,
                    getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                    latency,
                    time.time(),
                    provider,
                ),
            )
            self._db.commit()

    def _key(self, request: dict, cache_tag: str | None) -> str:
        content = {"request": request, "tag": cache_tag}
        if self.extra_body:
            content["extra_body"] = self.extra_body
        payload = json.dumps(content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
        cache_tag: str | None = None,
        role: str = "scorer",
        response_format: dict | None = None,
    ) -> str:
        request = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            request["seed"] = seed
        if response_format is not None:
            request["response_format"] = response_format
        key = self._key(request, cache_tag)
        usage = self._usage(role)
        cached = self._get(key)
        if cached is not None:
            with self._lock:
                usage.cache_hits += 1
            return cached
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                body = self.extra_body
                if self.fallbacks and attempt >= self.fallback_after:
                    chain = [*self.fallbacks, self.extra_body]
                    body = chain[(attempt - self.fallback_after) % len(chain)]
                resp = self.client.chat.completions.create(**request, extra_body=body)
                if not resp.choices or resp.choices[0].message.content is None:
                    raise EmptyCompletionError("empty completion")
            except (APIStatusError, APIConnectionError, EmptyCompletionError) as err:
                status = getattr(err, "status_code", None)
                name = f"HTTP {status}" if status is not None else type(err).__name__
                with self._lock:
                    usage.errors[name] = usage.errors.get(name, 0) + 1
                    self._db.execute(
                        "INSERT INTO errors VALUES (?, ?, ?, ?, ?, ?)",
                        (time.time(), self.model, role, name, attempt, json.dumps(body) if body else None),
                    )
                    self._db.commit()
                switchable = bool(self.fallbacks) and status in {400, 403, 404}
                retryable = status is None or status in RETRY_STATUS or switchable
                if not retryable or attempt == self.max_retries:
                    raise
                wait = min(60.0, 2.0**attempt) * random.uniform(0.8, 1.2)
                if status == 429:
                    try:
                        wait = max(wait, float(err.response.headers["retry-after"]))
                    except (KeyError, TypeError, ValueError, AttributeError):
                        pass
                with self._lock:
                    usage.retries += 1
                time.sleep(min(wait, 60.0))
                continue
            latency = time.monotonic() - t0
            choice = resp.choices[0]
            content = choice.message.content
            provider = (resp.model_extra or {}).get("provider") or "unknown"
            self._put(key, request, content, choice.finish_reason, resp.usage, latency, provider)
            with self._lock:
                usage.requests += 1
                usage.latency_sum += latency
                usage.providers[provider] = usage.providers.get(provider, 0) + 1
                usage.prompt_tokens += getattr(resp.usage, "prompt_tokens", 0) or 0
                usage.completion_tokens += getattr(resp.usage, "completion_tokens", 0) or 0
            return content
        raise RuntimeError("unreachable")

    def complete_many(self, prompts: Sequence[str], **kwargs) -> list[str]:
        futures = [self._pool.submit(self.complete, p, **kwargs) for p in prompts]
        return [f.result() for f in futures]

    def submit(self, prompt: str, **kwargs):
        return self._pool.submit(self.complete, prompt, **kwargs)

    def usage_report(self) -> dict:
        with self._lock:
            return {role: u.as_dict() for role, u in self.usage.items()}

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._lock:
            self._db.close()


class RoutedClient:
    def __init__(self, scorer: LLMClient, optimizer: LLMClient):
        self.scorer = scorer
        self.optimizer = optimizer

    def _target(self, role: str) -> LLMClient:
        return self.scorer if role == "scorer" else self.optimizer

    def complete(self, prompt: str, **kwargs) -> str:
        return self._target(kwargs.get("role", "scorer")).complete(prompt, **kwargs)

    def complete_many(self, prompts: Sequence[str], **kwargs) -> list[str]:
        return self._target(kwargs.get("role", "scorer")).complete_many(prompts, **kwargs)

    def submit(self, prompt: str, **kwargs):
        return self._target(kwargs.get("role", "scorer")).submit(prompt, **kwargs)

    def usage_report(self) -> dict:
        return {
            "scorer_client": {"model": self.scorer.model, **self.scorer.usage_report()},
            "optimizer_client": {"model": self.optimizer.model, **self.optimizer.usage_report()},
        }

    def close(self) -> None:
        self.scorer.close()
        self.optimizer.close()


SMALL_SCORER_MODEL = "google/gemma-3-4b-it"
SMALL_SCORER_PROVIDERS = {"provider": {"only": ["deepinfra/bf16"], "allow_fallbacks": False}}
SMALL_SCORER_FALLBACK = [
    {"provider": {"only": ["deepinfra/bf16/priority"], "allow_fallbacks": False}},
    {"provider": {"only": ["deepinfra/bf16/flex"], "allow_fallbacks": False}},
]
OPENROUTER_OPTIMIZER_MODEL = "google/gemma-4-31b-it"
OPENROUTER_OPTIMIZER_PROVIDERS = {
    "provider": {
        "only": ["deepinfra/fp8", "parasail/fp8", "makora/fp8", "primeintellect/fp8", "featherless/fp8"],
        "allow_fallbacks": False,
    }
}
LLAMA_SCORER_MODEL = "meta-llama/llama-3.1-8b-instruct"
LLAMA_SCORER_ROUTING = {"provider": {"allow_fallbacks": True}}
SETUPS = ("morpheus", "hybrid", "openrouter", "llama")


def openrouter_key() -> str:
    return os.environ.get("OPEN_ROUTER_API_KEY") or os.environ["OPENROUTER_API_KEY"]


def small_scorer(cache_path: Path, concurrency: int) -> LLMClient:
    return LLMClient(
        cache_path,
        model=SMALL_SCORER_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=openrouter_key(),
        concurrency=concurrency,
        extra_body=SMALL_SCORER_PROVIDERS,
        fallback_extra_body=SMALL_SCORER_FALLBACK,
    )


def openrouter_optimizer(cache_path: Path, concurrency: int) -> LLMClient:
    return LLMClient(
        cache_path,
        model=OPENROUTER_OPTIMIZER_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=openrouter_key(),
        concurrency=concurrency,
        extra_body=OPENROUTER_OPTIMIZER_PROVIDERS,
    )


def make_client(setup: str, cache_path: Path, *, scorer_concurrency: int = 16, optimizer_concurrency: int = 16):
    if setup == "morpheus":
        return LLMClient(cache_path, concurrency=scorer_concurrency)
    if setup == "hybrid":
        optimizer = LLMClient(cache_path, concurrency=optimizer_concurrency)
        return RoutedClient(small_scorer(cache_path, scorer_concurrency), optimizer)
    if setup == "llama":
        scorer = LLMClient(
            cache_path,
            model=LLAMA_SCORER_MODEL,
            base_url=OPENROUTER_BASE_URL,
            api_key=openrouter_key(),
            concurrency=scorer_concurrency,
            extra_body=LLAMA_SCORER_ROUTING,
        )
        return RoutedClient(scorer, openrouter_optimizer(cache_path, optimizer_concurrency))
    if setup == "openrouter":
        return RoutedClient(small_scorer(cache_path, scorer_concurrency), openrouter_optimizer(cache_path, optimizer_concurrency))
    raise ValueError(f"unknown setup {setup}")
