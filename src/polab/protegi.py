import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from polab.data import Splits, optimization_set
from polab.llm import OPTIMIZER_MAX_TOKENS, SCORER_MAX_TOKENS, LLMClient
from polab.task import BASELINE_QUESTIONS, Example, build_prompt, metrics, parse_label

METHOD = "protegi"
LABEL_NAMES = ("No", "Yes")
MIN_WORDS = 5
EVALUATORS = ("ucb", "bf")
LATER_FIELD_DEFAULTS = {"evaluator": "ucb", "original_edit_wording": False, "original_extraction": False}
TAGGED_RE = re.compile(r"<START>(.*?)(?:<END>|</START>|</END>)", re.DOTALL)
QUOTED_LINE_RE = re.compile(r'^\s*(?:>\s*)?(?:(?:[-*•]|\d+[.)])\s+)?["“](.+)["”]\s*$')
BLOCKQUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
PAIRED_WRAPPERS = (("**", "**"), ("__", "__"), ("`", "`"), ('"', '"'), ("“", "”"))

GRADIENT_TEMPLATE = """
I'm trying to write a zero-shot classifier prompt.

My current prompt is:
"{prompt}"

But this prompt gets the following examples wrong:
{error_string}

give {num_feedbacks} reasons why the prompt could have gotten these examples wrong.
Wrap each reason with <START> and <END>
"""

EDIT_TEMPLATE = """
I'm trying to write a zero-shot classifier.

My current prompt is:
"{prompt}"

But it gets the following examples wrong:
{error_str}

Based on these examples the problem with this prompt is that {feedback_str}

Based on the above information, write {steps_per_gradient} different improved prompts.
Each prompt is wrapped with <START> and <END>.

The {steps_per_gradient} new prompts are:
"""

ORIGINAL_EDIT_TEMPLATE = EDIT_TEMPLATE.replace(
    "Based on the above information, write {steps_per_gradient}",
    "Based on the above information, I wrote {steps_per_gradient}",
)

SYNONYM_TEMPLATE = (
    "Generate a variation of the following instruction while keeping the semantic meaning.\n\nInput: {prompt_section}\n\nOutput:"
)

STRUCTURED_GRADIENT_TEMPLATE = GRADIENT_TEMPLATE.replace(
    "Wrap each reason with <START> and <END>", 'Return the reasons in the field "reasons".'
)
STRUCTURED_EDIT_TEMPLATE = EDIT_TEMPLATE.replace(
    "Each prompt is wrapped with <START> and <END>.\n\nThe {steps_per_gradient} new prompts are:\n",
    'Return the new prompts in the field "prompts".\n',
)
STRUCTURED_SYNONYM_TEMPLATE = SYNONYM_TEMPLATE.replace("Output:", 'Return the variation in the field "variation".')


def json_schema(name: str, field: str, value: dict) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {field: value},
                "required": [field],
                "additionalProperties": False,
            },
        },
    }


STRING_LIST = {"type": "array", "items": {"type": "string"}}
GRADIENT_SCHEMA = json_schema("reasons", "reasons", STRING_LIST)
EDIT_SCHEMA = json_schema("prompts", "prompts", STRING_LIST)
SYNONYM_SCHEMA = json_schema("variation", "variation", {"type": "string"})


@dataclass(frozen=True)
class ProtegiConfig:
    preset: str = "full"
    beam_size: int = 4
    rounds: int = 6
    minibatch_size: int = 64
    n_gradients: int = 4
    errors_per_gradient: int = 4
    gradients_per_error: int = 4
    steps_per_gradient: int = 1
    mc_samples_per_step: int = 2
    max_expansion_factor: int = 8
    eval_rounds: int = 8
    eval_prompts_per_round: int = 8
    samples_per_eval: int | None = 32
    evals_per_candidate: int | None = None
    c: float = 2.0
    optimizer_temperature: float = 1.0
    mixed_error_groups: bool = True
    structured_output: bool = False
    max_pos_n: int | None = 50
    evaluator: str = "ucb"
    original_edit_wording: bool = False
    original_extraction: bool = False

    def __post_init__(self) -> None:
        if (self.samples_per_eval is None) == (self.evals_per_candidate is None):
            raise ValueError("set exactly one of samples_per_eval and evals_per_candidate")
        if self.evaluator not in EVALUATORS:
            raise ValueError(f"evaluator must be one of {EVALUATORS}")
        if self.evaluator == "bf" and self.samples_per_eval is None:
            raise ValueError("the bf evaluator needs samples_per_eval for its budget")
        if self.original_extraction and self.structured_output:
            raise ValueError("original_extraction applies to tagged text, not to structured output")

    def eval_budget(self) -> int:
        return self.samples_per_eval * self.eval_rounds * self.eval_prompts_per_round

    def bf_samples(self, n_candidates: int, n_examples: int) -> int:
        return min(n_examples, int(self.eval_budget() / n_candidates))

    def prompts_per_round(self, n_candidates: int) -> int:
        return min(self.eval_prompts_per_round, n_candidates)

    def bandit_samples(self, n_candidates: int, n_examples: int) -> int:
        if self.evals_per_candidate is None:
            samples = self.samples_per_eval
        else:
            pulls = self.eval_rounds * self.prompts_per_round(n_candidates)
            samples = (2 * self.evals_per_candidate * n_candidates + pulls) // (2 * pulls)
        return max(1, min(n_examples, samples))

    def bandit_budget(self, n_candidates: int, n_examples: int) -> int:
        return self.eval_rounds * self.prompts_per_round(n_candidates) * self.bandit_samples(n_candidates, n_examples)


FULL = ProtegiConfig(preset="full", gradients_per_error=4, samples_per_eval=32, evals_per_candidate=None)
LIGHT = ProtegiConfig(preset="light", gradients_per_error=1, samples_per_eval=None, evals_per_candidate=25)
FULL_SO = ProtegiConfig(preset="full_so", gradients_per_error=4, samples_per_eval=32, evals_per_candidate=None,
                        structured_output=True)
FULL_ALLPOS = ProtegiConfig(preset="full_allpos", gradients_per_error=4, samples_per_eval=32, evals_per_candidate=None,
                            structured_output=True, max_pos_n=None)
ORIGINAL = ProtegiConfig(
    preset="original",
    beam_size=4,
    rounds=6,
    minibatch_size=64,
    n_gradients=4,
    errors_per_gradient=4,
    gradients_per_error=1,
    steps_per_gradient=1,
    mc_samples_per_step=2,
    max_expansion_factor=8,
    eval_rounds=8,
    eval_prompts_per_round=8,
    samples_per_eval=32,
    evals_per_candidate=None,
    c=1.0,
    optimizer_temperature=0.7,
    mixed_error_groups=False,
    structured_output=False,
    max_pos_n=None,
    evaluator="bf",
    original_edit_wording=True,
    original_extraction=True,
)
PRESETS = {"full": FULL, "light": LIGHT, "full_so": FULL_SO, "full_allpos": FULL_ALLPOS, "original": ORIGINAL}


def flush_left(text: str) -> str:
    return "\n".join(line.lstrip() for line in text.split("\n"))


def clean_text(text: str) -> str:
    text = text.strip()
    changed = True
    while changed:
        changed = False
        unquoted = re.sub(r"^>\s*", "", text).strip()
        if unquoted != text:
            text = unquoted
            changed = True
        for left, right in PAIRED_WRAPPERS:
            if len(text) > len(left) + len(right) and text.startswith(left) and text.endswith(right):
                text = text[len(left) : -len(right)].strip()
                changed = True
    return text


def is_valid_text(text: str) -> bool:
    return len(re.findall(r"\w+", text)) >= MIN_WORDS


def extract_tagged(completion: str) -> tuple[list[str], int]:
    items = [clean_text(t) for t in TAGGED_RE.findall(completion)]
    valid = [t for t in items if is_valid_text(t)]
    return valid, len(items) - len(valid)


def parse_tagged_text_original(text: str, start_tag: str = "<START>", end_tag: str = "<END>") -> list[str]:
    texts = []
    while True:
        start_index = text.find(start_tag)
        if start_index == -1:
            break
        end_index = text.find(end_tag, start_index)
        if end_index == -1:
            break
        start_index += len(start_tag)
        texts.append(text[start_index:end_index].strip())
        text = text[end_index + len(end_tag) :]
    return texts


OPTION_HEADER_RE = re.compile(
    r"^\s*(#{1,6}\s*)?(\*\*)?\s*(option|variation|version|alternative)\s*\d+\b.*$", re.IGNORECASE
)
PREFACE_RE = re.compile(r"^\s*(here\s+(is|are)|sure|certainly|below\s+(is|are))\b.*:\s*$", re.IGNORECASE)
COMMENTARY_RE = re.compile(
    r"^\s*(-{3,}|(#{1,6}\s*)?(\*\*)?\s*(why\b|key changes|changes made|explanation|notes?\b|rationale))", re.IGNORECASE
)


def extract_variation(completion: str) -> str | None:
    text = completion.strip()
    lines = text.splitlines()
    for k, line in enumerate(lines):
        quoted = QUOTED_LINE_RE.match(line)
        if quoted is not None:
            candidate = clean_text(quoted.group(1))
        elif BLOCKQUOTE_RE.match(line) is not None:
            block = []
            for follow in lines[k:]:
                match = BLOCKQUOTE_RE.match(follow)
                if match is None:
                    break
                block.append(match.group(1))
            candidate = clean_text("\n".join(block))
        else:
            continue
        if is_valid_text(candidate):
            return candidate
    headers = [k for k, line in enumerate(lines) if OPTION_HEADER_RE.match(line)]
    if headers:
        end = headers[1] if len(headers) > 1 else len(lines)
        body = lines[headers[0] + 1 : end]
        rest = OPTION_HEADER_RE.sub("", lines[headers[0]]).strip(" *:#")
        candidate = clean_text("\n".join(cut_commentary(([rest] if len(rest.split()) >= 5 else []) + body)))
        if is_valid_text(candidate):
            return candidate
    if lines and PREFACE_RE.match(lines[0]):
        lines = lines[1:]
    candidate = clean_text("\n".join(cut_commentary(lines)))
    if is_valid_text(candidate):
        return candidate
    return None


def cut_commentary(lines: list[str]) -> list[str]:
    for k, line in enumerate(lines):
        if COMMENTARY_RE.match(line):
            return lines[:k]
    return lines


def error_string(items: list[tuple[str, int, int]]) -> str:
    out = ""
    for k, (text, label, pred) in enumerate(items):
        out += f"## Example {k + 1}\n"
        out += f'Text: "{text.strip()}"\nLabel: {LABEL_NAMES[label]}\nPrediction: {LABEL_NAMES[pred]}\n\n'
    return out.strip()


def gradient_prompt(question: str, errors: str, num_feedbacks: int, structured: bool = False) -> str:
    template = STRUCTURED_GRADIENT_TEMPLATE if structured else GRADIENT_TEMPLATE
    return flush_left(template.format(prompt=question, error_string=errors, num_feedbacks=num_feedbacks))


def edit_prompt(
    question: str,
    errors: str,
    feedback: str,
    steps_per_gradient: int,
    structured: bool = False,
    original_wording: bool = False,
) -> str:
    if structured:
        template = STRUCTURED_EDIT_TEMPLATE
    else:
        template = ORIGINAL_EDIT_TEMPLATE if original_wording else EDIT_TEMPLATE
    return flush_left(
        template.format(prompt=question, error_str=errors, feedback_str=feedback, steps_per_gradient=steps_per_gradient)
    )


def synonym_prompt(section: str, structured: bool = False) -> str:
    template = STRUCTURED_SYNONYM_TEMPLATE if structured else SYNONYM_TEMPLATE
    return template.format(prompt_section=section)


def structured_value(completion: str, field: str):
    try:
        return json.loads(completion)[field]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def sample_errors(rng: random.Random, error_idxs: list[int], examples: list, k: int, mixed: bool) -> list[int]:
    k = min(len(error_idxs), k)
    if not mixed:
        return rng.sample(error_idxs, k)
    missed = [i for i in error_idxs if examples[i].label == 1]
    false_alarms = [i for i in error_idxs if examples[i].label == 0]
    n_missed = min(len(missed), max(k // 2, k - len(false_alarms)))
    chosen = rng.sample(missed, n_missed) + rng.sample(false_alarms, k - n_missed)
    rng.shuffle(chosen)
    return chosen


def call_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF


def dedup(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def run_dir(out_dir: Path, category: str, seed: int) -> Path:
    return Path(out_dir) / METHOD / category / f"seed{seed}"


def config_dict(config: ProtegiConfig) -> dict:
    out = json.loads(json.dumps(asdict(config)))
    for key, default in LATER_FIELD_DEFAULTS.items():
        if out[key] == default:
            del out[key]
    return out


class _Run:
    def __init__(self, client: LLMClient, splits: Splits, category: str, seed: int, config: ProtegiConfig, out_dir: Path):
        self.client = client
        self.category = category
        self.seed = seed
        self.config = config
        self.dir = run_dir(out_dir, category, seed)
        self.examples: list[Example] = optimization_set(splits, category, max_pos_n=config.max_pos_n)
        self.rng = random.Random(f"protegi-{category}-{seed}")
        self.tag_prefix = f"{METHOD}/{config.preset}/{category}/seed{seed}"
        self.scorer_evals = 0
        self.optimizer_calls = 0
        self.parse_failures = 0
        self.discarded_items = 0
        self.call_errors = 0
        self.origins: dict[str, dict] = {}
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return round(time.monotonic() - self.t0, 1)

    def predict(self, pairs: list[tuple[str, Example]]) -> list[int]:
        futures = [
            self.client.submit(
                build_prompt(ex.text, question), temperature=0.0, max_tokens=SCORER_MAX_TOKENS, role="scorer"
            )
            for question, ex in pairs
        ]
        self.scorer_evals += len(pairs)
        return [parse_label(f.result()) for f in futures]

    def generate(self, requests: list[tuple[str, str]], schema: dict | None = None) -> list[str | None]:
        futures = [
            self.client.submit(
                prompt,
                temperature=self.config.optimizer_temperature,
                max_tokens=OPTIMIZER_MAX_TOKENS,
                seed=call_seed(tag),
                cache_tag=tag,
                role="optimizer",
                response_format=schema if self.config.structured_output else None,
            )
            for tag, prompt in requests
        ]
        self.optimizer_calls += len(requests)
        out: list[str | None] = []
        for f in futures:
            try:
                out.append(f.result())
            except Exception:
                self.call_errors += 1
                out.append(None)
        return out

    def parse_list(self, completion: str | None, field: str) -> list[str]:
        if not self.config.structured_output:
            return self.parse_tagged(completion)
        value = None if completion is None else structured_value(completion, field)
        raw = [t.strip() for t in value if isinstance(t, str)] if isinstance(value, list) else []
        items = [t for t in raw if is_valid_text(t)]
        self.discarded_items += len(raw) - len(items)
        if not items:
            self.parse_failures += 1
        return items

    def parse_text(self, completion: str | None) -> str | None:
        if not self.config.structured_output:
            return self.parse_synonym(completion)
        value = None if completion is None else structured_value(completion, "variation")
        text = value.strip() if isinstance(value, str) else None
        if text is None or not is_valid_text(text):
            self.parse_failures += 1
            return None
        return text

    def parse_tagged(self, completion: str | None) -> list[str]:
        if self.config.original_extraction:
            items, discarded = ([], 0) if completion is None else (parse_tagged_text_original(completion), 0)
        else:
            items, discarded = ([], 0) if completion is None else extract_tagged(completion)
        self.discarded_items += discarded
        if not items:
            self.parse_failures += 1
        return items

    def parse_synonym(self, completion: str | None) -> str | None:
        if self.config.original_extraction:
            text = completion if completion else None
        else:
            text = None if completion is None else extract_variation(completion)
        if text is None:
            self.parse_failures += 1
        return text

    def expand(self, beam: list[str], step: int) -> tuple[list[str], dict]:
        cfg = self.config
        minibatch = self.rng.sample(self.examples, k=cfg.minibatch_size)
        m = len(minibatch)
        preds = self.predict([(q, ex) for q in beam for ex in minibatch])

        minibatch_log = []
        groups = []
        for b in range(len(beam)):
            p = preds[b * m : (b + 1) * m]
            error_idxs = [i for i, ex in enumerate(minibatch) if ex.label != p[i]]
            minibatch_log.append(
                {"parent": b, "accuracy": round(1 - len(error_idxs) / m, 4), "n_errors": len(error_idxs)}
            )
            for g in range(cfg.n_gradients):
                sample_idxs = sample_errors(
                    self.rng, error_idxs, minibatch, cfg.errors_per_gradient, cfg.mixed_error_groups
                )
                items = [(minibatch[i].text, minibatch[i].label, p[i]) for i in sample_idxs]
                groups.append(
                    {
                        "parent": b,
                        "group": g,
                        "error_string": error_string(items),
                        "error_row_ids": [minibatch[i].row_id for i in sample_idxs],
                        "error_labels": [minibatch[i].label for i in sample_idxs],
                    }
                )

        prefix = f"{self.tag_prefix}/round{step}"
        grad_out = self.generate(
            [
                (
                    f"{prefix}/beam{gr['parent']}/grad{gr['group']}",
                    gradient_prompt(beam[gr["parent"]], gr["error_string"], cfg.gradients_per_error, cfg.structured_output),
                )
                for gr in groups
            ],
            GRADIENT_SCHEMA,
        )
        feedbacks = []
        gradient_log = []
        for gr, completion in zip(groups, grad_out, strict=True):
            parsed = self.parse_list(completion, "reasons")
            gradient_log.append(
                {
                    "parent": gr["parent"],
                    "group": gr["group"],
                    "error_row_ids": gr["error_row_ids"],
                    "error_labels": gr["error_labels"],
                    "gradients": parsed,
                }
            )
            for k, feedback in enumerate(parsed):
                feedbacks.append({**gr, "index": k, "gradient": feedback})

        edit_out = self.generate(
            [
                (
                    f"{prefix}/beam{fb['parent']}/edit{fb['group']}.{fb['index']}",
                    edit_prompt(beam[fb["parent"]], fb["error_string"], fb["gradient"], cfg.steps_per_gradient,
                                cfg.structured_output, cfg.original_edit_wording),
                )
                for fb in feedbacks
            ],
            EDIT_SCHEMA,
        )
        new_sections: list[list[str]] = [[] for _ in beam]
        section_gradient: dict[tuple[int, int], str] = {}
        for fb, completion in zip(feedbacks, edit_out, strict=True):
            b = fb["parent"]
            for section in self.parse_list(completion, "prompts"):
                section_gradient[(b, len(new_sections[b]))] = fb["gradient"]
                new_sections[b].append(section)
                self.origins.setdefault(
                    section, {"round": step, "kind": "edit", "parent": beam[b], "gradient": fb["gradient"]}
                )

        mc_jobs = []
        for b, question in enumerate(beam):
            for i, section in enumerate([*new_sections[b], question]):
                for j in range(cfg.mc_samples_per_step):
                    mc_jobs.append((b, i, section, f"{prefix}/beam{b}/mc{i}.{j}"))
        mc_out = self.generate(
            [(tag, synonym_prompt(section, cfg.structured_output)) for _, _, section, tag in mc_jobs], SYNONYM_SCHEMA
        )
        mc_sections: list[list[str]] = [[] for _ in beam]
        for (b, i, section, _), completion in zip(mc_jobs, mc_out, strict=True):
            variant = self.parse_text(completion)
            if variant is None:
                continue
            mc_sections[b].append(variant)
            self.origins.setdefault(
                variant,
                {"round": step, "kind": "mc", "parent": section, "gradient": section_gradient.get((b, i))},
            )

        successors = []
        for b in range(len(beam)):
            combined = dedup(new_sections[b] + mc_sections[b])
            if len(combined) > cfg.max_expansion_factor:
                combined = self.rng.sample(combined, k=cfg.max_expansion_factor)
            successors += combined
        pool = dedup(successors + beam)
        log = {
            "minibatch_row_ids": [ex.row_id for ex in minibatch],
            "minibatch": minibatch_log,
            "gradients": gradient_log,
            "n_edits": [len(s) for s in new_sections],
            "n_mc": [len(s) for s in mc_sections],
        }
        return pool, log

    def bandit(self, candidates: list[str]) -> tuple[list[float], list[int], dict]:
        cfg = self.config
        n = len(candidates)
        per_round = cfg.prompts_per_round(n)
        samples = cfg.bandit_samples(n, len(self.examples))
        counts = np.zeros(n)
        sums = np.zeros(n)
        for ri in range(cfg.eval_rounds):
            if np.sum(counts) == 0:
                chosen = self.rng.sample(range(n), per_round)
            else:
                means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts != 0)
                ucb = means + cfg.c * np.sqrt(np.log(ri + 1) / (counts + 1e-3))
                chosen = [int(i) for i in np.argsort(ucb)[::-1][:per_round]]
            data = self.rng.sample(self.examples, samples)
            preds = self.predict([(candidates[i], ex) for i in chosen for ex in data])
            for k, i in enumerate(chosen):
                p = preds[k * samples : (k + 1) * samples]
                score = sum(int(ex.label == y) for ex, y in zip(data, p, strict=True)) / samples
                counts[i] += samples
                sums[i] += score * samples
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts != 0)
        info = {
            "samples_per_eval": samples,
            "prompts_per_round": per_round,
            "bandit_evals": cfg.eval_rounds * per_round * samples,
        }
        return [float(x) for x in means], [int(x) for x in counts], info

    def brute_force(self, candidates: list[str]) -> tuple[list[float], list[int], dict]:
        n = len(candidates)
        if n == 1:
            return [1.0], [0], {"evaluator": "bf", "samples_per_candidate": 0, "selection_evals": 0}
        samples = self.config.bf_samples(n, len(self.examples))
        data = self.rng.sample(self.examples, samples)
        preds = self.predict([(q, ex) for q in candidates for ex in data])
        scores = []
        for k in range(n):
            p = preds[k * samples : (k + 1) * samples]
            scores.append(sum(int(ex.label == y) for ex, y in zip(data, p, strict=True)) / samples)
        info = {"evaluator": "bf", "samples_per_candidate": samples, "selection_evals": n * samples}
        return scores, [samples] * n, info

    def score_candidates(self, candidates: list[str]) -> tuple[list[float], list[int], dict]:
        if self.config.evaluator == "bf":
            return self.brute_force(candidates)
        return self.bandit(candidates)

    def record(self, question: str, score: float, n_evals: int) -> dict:
        origin = self.origins.get(question, {})
        return {
            "question": question,
            "score": round(score, 6),
            "n_evals": n_evals,
            "origin_round": origin.get("round"),
            "origin_kind": origin.get("kind"),
        }

    def progress(self) -> dict:
        return {
            "scorer_evals_cum": self.scorer_evals,
            "optimizer_calls_cum": self.optimizer_calls,
            "optimizer_parse_failures_cum": self.parse_failures,
            "optimizer_discarded_items_cum": self.discarded_items,
            "optimizer_call_errors_cum": self.call_errors,
            "elapsed_s": self.elapsed(),
        }

    def run(self) -> dict:
        cfg = self.config
        self.dir.mkdir(parents=True, exist_ok=True)
        history_path = self.dir / "history.jsonl"
        p0 = BASELINE_QUESTIONS[self.category]
        self.origins[p0] = {"round": 0, "kind": "p0", "parent": None, "gradient": None}
        with history_path.open("w", encoding="utf-8") as history:
            preds = self.predict([(p0, ex) for ex in self.examples])
            labels = [ex.label for ex in self.examples]
            p0_score = sum(int(y == p) for y, p in zip(labels, preds, strict=True)) / len(labels)
            beam = [p0]
            beam_scores = [p0_score]
            beam_counts = [len(self.examples)]
            entry = {
                "step": 0,
                "candidates": [self.record(p0, p0_score, len(self.examples))],
                "top": beam,
                "top_scores": beam_scores,
                "p0_metrics": metrics(labels, preds),
                **self.progress(),
            }
            history.write(json.dumps(entry, ensure_ascii=False) + "\n")
            history.flush()
            for step in range(1, cfg.rounds + 1):
                parents = list(beam)
                pool, log = self.expand(parents, step)
                scores, counts, info = self.score_candidates(pool)
                n_evals = dict(zip(pool, counts, strict=True))
                ranked = sorted(zip(scores, pool, strict=True), reverse=True)
                beam = [q for _, q in ranked[: cfg.beam_size]]
                beam_scores = [s for s, _ in ranked[: cfg.beam_size]]
                beam_counts = [n_evals[q] for q in beam]
                entry = {
                    "step": step,
                    "parents": parents,
                    "n_candidates": len(pool),
                    **info,
                    "minibatch_evals": len(parents) * cfg.minibatch_size,
                    "candidates": [self.record(q, s, n_evals[q]) for s, q in ranked],
                    "top": beam,
                    "top_scores": beam_scores,
                    **log,
                    **self.progress(),
                }
                history.write(json.dumps(entry, ensure_ascii=False) + "\n")
                history.flush()
                print(
                    f"[protegi {self.category} seed{self.seed}] round {step}/{cfg.rounds}: "
                    f"{len(pool)} candidates, best beam score {beam_scores[0]:.3f}, {self.elapsed():.0f}s",
                    flush=True,
                )
        top = [
            {
                "question": q,
                "train_score": round(s, 6),
                "n_evals": c,
                "origin_round": self.origins.get(q, {}).get("round"),
                "origin_kind": self.origins.get(q, {}).get("kind"),
                "gradient": self.origins.get(q, {}).get("gradient"),
            }
            for q, s, c in zip(beam, beam_scores, beam_counts, strict=True)
        ]
        summary = {
            "method": METHOD,
            "category": self.category,
            "seed": self.seed,
            "config": config_dict(cfg),
            "n_optimization_examples": len(self.examples),
            "p0_question": p0,
            "p0_train_score": round(p0_score, 6),
            "top_candidates": top,
            "best_question": top[0]["question"],
            "best_question_round": top[0]["origin_round"],
            "scorer_evals": self.scorer_evals,
            "optimizer_calls": self.optimizer_calls,
            "optimizer_parse_failures": self.parse_failures,
            "optimizer_discarded_items": self.discarded_items,
            "optimizer_call_errors": self.call_errors,
            "elapsed_s": self.elapsed(),
        }
        tmp = self.dir / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "summary.json")
        return summary


def run_protegi(
    client: LLMClient, splits: Splits, category: str, seed: int, config: ProtegiConfig, out_dir: Path
) -> dict:
    summary_path = run_dir(out_dir, category, seed) / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("config") != config_dict(config):
            raise ValueError(
                f"{summary_path} was written with a different config (preset {summary.get('config', {}).get('preset')}); "
                "use another out_dir"
            )
        return summary
    return _Run(client, splits, category, seed, config, out_dir).run()


def run_all(
    client: LLMClient,
    splits: Splits,
    categories: list[str],
    seeds: list[int],
    config: ProtegiConfig,
    out_dir: Path,
    max_workers: int = 24,
) -> list[dict]:
    jobs = [(category, seed) for category in categories for seed in seeds]
    results: dict[tuple[str, int], dict] = {}
    failures = []
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="protegi") as pool:
        futures = {
            pool.submit(run_protegi, client, splits, category, seed, config, out_dir): (category, seed)
            for category, seed in jobs
        }
        for future in as_completed(futures):
            category, seed = futures[future]
            try:
                summary = future.result()
            except Exception as err:
                failures.append(f"{category} seed{seed}: {err!r}")
                print(f"[protegi {category} seed{seed}] failed: {err!r}", flush=True)
                continue
            results[(category, seed)] = summary
            print(
                f"[protegi {category} seed{seed}] done: best train score {summary['top_candidates'][0]['train_score']:.3f}, "
                f"{summary['scorer_evals']} scorer evaluations, {summary['optimizer_calls']} optimizer calls",
                flush=True,
            )
    if failures:
        raise RuntimeError("protegi jobs failed (finished jobs are saved, rerun resumes): " + "; ".join(failures))
    return [results[job] for job in jobs]
