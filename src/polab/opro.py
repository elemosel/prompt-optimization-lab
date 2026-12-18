import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from polab.data import Splits, optimization_set
from polab.llm import OPTIMIZER_MAX_TOKENS, SCORER_MAX_TOKENS, LLMClient
from polab.task import BASELINE_QUESTIONS, SYSTEM_PROMPT, Example, build_prompt, confusion, is_parseable, parse_label

METHOD = "opro"
START_TAG = "<INS>"
END_TAG = "</INS>"

META_PROMPT_HEAD = (
    "Your task is to generate the instruction <INS>."
    " Below are some previous instructions with their scores."
    " The score ranges from 0 to 100.\n"
)
EXEMPLARS_HEAD = "Below are some problems.\n"
PALM_META_PROMPT_HEAD = (
    "I have some texts along with their corresponding scores."
    " The texts are arranged in ascending order based on their scores,"
    " where higher scores indicate better quality.\n\n"
)
PALM_EXEMPLARS_HEAD = (
    "The following exemplars show how to apply your text: you replace"
    " <INS> in each input with your text, then read the input and give"
    " an output. We say your output is wrong if your output is"
    " different from the given output, and we say your output is"
    " correct if they are the same. When replacing <INS> with an old"
    " piece of text above, we get wrong outputs on the following"
    " inputs.\n\n"
)
PALM_META_PROMPT_TAIL = (
    "\n\nWrite your new text that is different from the old ones and"
    " has a score as high as possible. Write the text in square brackets."
)
META_PROMPT_TAIL = (
    "\n\nGenerate an instruction that"
    " is different from all the instructions <INS> above,"
    " and has a higher score than all the instructions <INS> above."
    " The instruction should begin with <INS> and end with </INS>."
    " The instruction should be concise, effective,"
    " and generally applicable to all problems above."
)
STRUCTURED_META_PROMPT_TAIL = (
    "\n\nGenerate an instruction that"
    " is different from all the instructions <INS> above,"
    " and has a higher score than all the instructions <INS> above."
    " Return the instruction in the field \"instruction\"."
    " The instruction should be concise, effective,"
    " and generally applicable to all problems above."
)
INSTRUCTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "instruction",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"instruction": {"type": "string"}},
            "required": ["instruction"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class OproConfig:
    name: str = "full"
    n_steps: int = 17
    instructions_per_step: int = 8
    max_num_instructions: int = 20
    num_score_buckets: int = 100
    num_exemplars: int = 3
    old_instruction_score_threshold: float = 0.3
    max_instruction_length: int = 500
    optimizer_temperature: float = 1.0
    optimizer_max_tokens: int = OPTIMIZER_MAX_TOKENS
    scorer_temperature: float = 0.0
    scorer_max_tokens: int = SCORER_MAX_TOKENS
    n_top_candidates: int = 4
    stratified_exemplars: bool = True
    meta_prompt_style: str = "palm"
    structured_output: bool = False
    resample_until_new: bool = True
    max_calls_per_step: int = 32
    max_pos_n: int | None = 50
    data_seed: int = 42
    skip_empty_instruction: bool = True
    initial_in_seen: bool = True
    exemplar_slot: str = START_TAG


FULL = OproConfig(name="full", n_steps=17)
LIGHT = OproConfig(name="light", n_steps=8)
FULL_V4 = OproConfig(name="full_v4", n_steps=17, meta_prompt_style="gpt", num_exemplars=0, max_instruction_length=0,
                     structured_output=True)
FULL_ALLPOS = OproConfig(name="full_allpos", n_steps=17, meta_prompt_style="gpt", num_exemplars=0, max_instruction_length=0,
                         structured_output=True, max_pos_n=None)
ORIGINAL = OproConfig(name="original", n_steps=17, instructions_per_step=8, max_num_instructions=20, num_score_buckets=100,
                      num_exemplars=3, stratified_exemplars=False, old_instruction_score_threshold=0.3,
                      max_instruction_length=500, optimizer_temperature=1.0, optimizer_max_tokens=1024,
                      meta_prompt_style="palm", structured_output=False, resample_until_new=False, max_pos_n=None,
                      skip_empty_instruction=False, initial_in_seen=False)
FULL_ALLPOS_QSLOT = OproConfig(name="full_allpos_qslot", n_steps=17, meta_prompt_style="gpt", num_exemplars=3,
                               max_instruction_length=0, structured_output=True, max_pos_n=None, exemplar_slot="[QUESTION]")
PRESETS = {"full": FULL, "light": LIGHT, "full_v4": FULL_V4, "full_allpos": FULL_ALLPOS, "original": ORIGINAL,
           "full_allpos_qslot": FULL_ALLPOS_QSLOT}


def same_config(stored: dict | None, config: OproConfig) -> bool:
    if stored is None:
        return False
    defaults = {f.name: f.default for f in fields(OproConfig)}
    current = asdict(config)
    return set(stored) <= set(current) and all(stored.get(k, defaults[k]) == v for k, v in current.items())


def bucketize(score: float, n_buckets: int) -> int:
    return round(score * n_buckets)


def instruction_score_pairs(entries: list[dict], config: OproConfig) -> tuple[str, int]:
    shown = sorted(entries, key=lambda e: e["score"])[-config.max_num_instructions :]
    text = ""
    n_shown = 0
    for entry in shown:
        if not config.old_instruction_score_threshold or entry["score"] >= config.old_instruction_score_threshold:
            text += f"\ntext:\n{entry['question']}\nscore:\n{bucketize(entry['score'], config.num_score_buckets)}\n"
            n_shown += 1
    return text, n_shown


def exemplar_block(exemplars: list[Example], style: str, slot: str = START_TAG) -> str:
    text = EXEMPLARS_HEAD if style == "gpt" else PALM_EXEMPLARS_HEAD
    for example in exemplars:
        answer = "yes" if example.label == 1 else "no"
        if style == "gpt":
            text += f"\nProblem:\n{SYSTEM_PROMPT}{example.text}\n{slot}\n"
            text += f"\nGround truth answer:\n{answer}\n"
        else:
            text += f"\ninput:\n{SYSTEM_PROMPT}{example.text}\n{slot}\n"
            text += f"\noutput:\n{answer}\n"
    return text


def build_meta_prompt(entries: list[dict], exemplars: list[Example], config: OproConfig) -> tuple[str, int]:
    pairs, n_shown = instruction_score_pairs(entries, config)
    style = config.meta_prompt_style
    block = "\n\n" + exemplar_block(exemplars, style, config.exemplar_slot) if exemplars else ""
    if style == "gpt":
        tail = STRUCTURED_META_PROMPT_TAIL if config.structured_output else META_PROMPT_TAIL
        return META_PROMPT_HEAD + pairs + block + tail, n_shown
    if style == "palm":
        return PALM_META_PROMPT_HEAD + pairs + block + PALM_META_PROMPT_TAIL, n_shown
    raise ValueError(f"unknown meta prompt style {style}")


def extract_instruction(raw: str) -> tuple[str, bool]:
    start = raw.index(START_TAG) + len(START_TAG) if START_TAG in raw else 0
    end = raw.index(END_TAG) if END_TAG in raw else len(raw)
    tagged = START_TAG in raw and END_TAG in raw and end >= start
    return raw[start:end].strip(), tagged


def extract_structured(raw: str) -> tuple[str, bool]:
    try:
        value = json.loads(raw)["instruction"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "", False
    return (value, True) if isinstance(value, str) else ("", False)


def extract_string_in_square_brackets(raw: str) -> tuple[str, bool]:
    found = re.findall(r"\[.*?\]", raw)
    return (found[0][1:-1], True) if found else ("", False)


def polish_sentence(sentence: str) -> str:
    sentence = sentence.strip()
    if sentence:
        sentence = sentence.replace("**", "")
        if len(sentence) > 1:
            sentence = sentence[0].upper() + sentence[1:]
    return sentence


def instruction_md5(instruction: str) -> str:
    return hashlib.md5(instruction.encode("utf-8")).hexdigest()


def sample_exemplars(rng: random.Random, examples: list[Example], config: OproConfig) -> list[int]:
    if config.num_exemplars == 0:
        return []
    if not config.stratified_exemplars:
        return sorted(rng.sample(range(len(examples)), config.num_exemplars))
    positives = [i for i, e in enumerate(examples) if e.label == 1]
    negatives = [i for i, e in enumerate(examples) if e.label == 0]
    chosen = [rng.choice(positives), rng.choice(negatives)]
    rest = [i for i in range(len(examples)) if i not in chosen]
    chosen += rng.sample(rest, config.num_exemplars - len(chosen))
    return sorted(chosen)


def call_seed(category: str, seed: int, step: int, index: int) -> int:
    digest = hashlib.sha256(f"{METHOD}/{category}/{seed}/{step}/{index}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def score_questions(client: LLMClient, questions: list[str], examples: list[Example], config: OproConfig) -> list[dict]:
    if not questions:
        return []
    labels = [e.label for e in examples]
    prompts = [build_prompt(e.text, q) for q in questions for e in examples]
    answers = client.complete_many(
        prompts,
        temperature=config.scorer_temperature,
        max_tokens=config.scorer_max_tokens,
        role="scorer",
    )
    n = len(examples)
    results = []
    for i, question in enumerate(questions):
        chunk = answers[i * n : (i + 1) * n]
        preds = [parse_label(a) for a in chunk]
        results.append(
            {
                "question": question,
                "score": sum(p == y for p, y in zip(preds, labels, strict=True)) / n,
                "n_evals": n,
                "unparseable": sum(not is_parseable(a) for a in chunk),
                "confusion": confusion(labels, preds),
            }
        )
    return results


def propose(
    client: LLMClient,
    meta_prompt: str,
    category: str,
    seed: int,
    step: int,
    config: OproConfig,
    start: int = 0,
    n: int | None = None,
) -> list[dict]:
    indices = range(start, start + (config.instructions_per_step if n is None else n))
    futures = [
        client.submit(
            meta_prompt,
            temperature=config.optimizer_temperature,
            max_tokens=config.optimizer_max_tokens,
            seed=call_seed(category, seed, step, i),
            cache_tag=f"{METHOD}/{category}/seed{seed}/step{step}/call{i}",
            role="optimizer",
            response_format=INSTRUCTION_SCHEMA if config.structured_output else None,
        )
        for i in indices
    ]
    calls = []
    for i, future in zip(indices, futures, strict=True):
        try:
            raw = future.result()
        except Exception as err:
            error = f"{type(err).__name__}: {err}"
            calls.append({"call": i, "status": "error", "tagged": False, "question": None, "error": error})
            continue
        if config.structured_output:
            question, tagged = extract_structured(raw)
        elif config.meta_prompt_style == "gpt":
            question, tagged = extract_instruction(raw)
        else:
            question, tagged = extract_string_in_square_brackets(raw)
        calls.append({"call": i, "status": None, "tagged": tagged, "question": polish_sentence(question)})
    return calls


def ranking(entries: list[dict], k: int) -> list[dict]:
    unique: dict[str, dict] = {}
    for entry in entries:
        unique.setdefault(entry["question"], entry)
    return sorted(unique.values(), key=lambda e: (-e["score"], e["order"]))[:k]


def run_opro(client: LLMClient, splits: Splits, category: str, seed: int, config: OproConfig, out_dir: Path) -> dict:
    run_dir = Path(out_dir) / METHOD / category / f"seed{seed}"
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not same_config(summary.get("config"), config):
            raise ValueError(f"{summary_path} was written with another config; use another out_dir")
        return summary
    run_dir.mkdir(parents=True, exist_ok=True)
    examples = optimization_set(splits, category, max_pos_n=config.max_pos_n, seed=config.data_seed)
    rng = random.Random(f"opro-{category}-{seed}")
    t0 = time.monotonic()
    entries: list[dict] = []
    seen: set[str] = set()
    counts = {"scorer_evals": 0, "optimizer_calls": 0, "parse_failures": 0, "errors": 0, "duplicates": 0, "filtered": 0}

    def add_scored(scored: list[dict], step: int) -> list[dict]:
        candidates = []
        for result in scored:
            counts["scorer_evals"] += result["n_evals"]
            entries.append({"question": result["question"], "score": result["score"], "n_evals": result["n_evals"],
                            "step": step, "order": len(entries)})
            candidates.append(result)
        return candidates

    def record(step: int, candidates: list[dict], extra: dict) -> dict:
        top = ranking(entries, config.n_top_candidates)
        row = {
            "step": step,
            "candidates": candidates,
            "top": [e["question"] for e in top],
            "top_scores": [e["score"] for e in top],
            "best_score": top[0]["score"],
            "scorer_evals_cum": counts["scorer_evals"],
            "optimizer_calls_cum": counts["optimizer_calls"],
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        row.update(extra)
        return row

    with (run_dir / "history.jsonl").open("w", encoding="utf-8") as history:
        p0 = BASELINE_QUESTIONS[category]
        if config.initial_in_seen:
            seen.add(instruction_md5(p0))
        candidates = add_scored(score_questions(client, [p0], examples, config), 0)
        history.write(json.dumps(record(0, candidates, {}), ensure_ascii=False) + "\n")
        history.flush()

        for step in range(1, config.n_steps + 1):
            exemplar_ids = sample_exemplars(rng, examples, config)
            exemplars = [examples[i] for i in exemplar_ids]
            meta_prompt, n_shown = build_meta_prompt(entries, exemplars, config)
            calls = []
            to_evaluate = []
            step_counts = {"parse_failures": 0, "errors": 0, "duplicates": 0, "filtered": 0}
            while True:
                missing = config.instructions_per_step - len(to_evaluate)
                if not config.resample_until_new and calls:
                    break
                n_new = min(missing, config.max_calls_per_step - len(calls))
                if missing <= 0 or n_new <= 0:
                    break
                batch = propose(client, meta_prompt, category, seed, step, config, start=len(calls), n=n_new)
                calls.extend(batch)
                counts["optimizer_calls"] += len(batch)
                for call in batch:
                    if call["status"] == "error":
                        step_counts["errors"] += 1
                        continue
                    question = call["question"]
                    if not call["tagged"] or not question:
                        step_counts["parse_failures"] += 1
                    if not question and config.skip_empty_instruction:
                        call["status"] = "empty"
                        continue
                    key = instruction_md5(question)
                    if key in seen:
                        call["status"] = "duplicate"
                        step_counts["duplicates"] += 1
                        continue
                    seen.add(key)
                    if config.max_instruction_length and len(question) > config.max_instruction_length:
                        call["status"] = "too_long"
                        step_counts["filtered"] += 1
                        continue
                    if "INS" in question:
                        call["status"] = "contains_INS"
                        step_counts["filtered"] += 1
                        continue
                    call["status"] = "scored"
                    to_evaluate.append(question)
            for name, value in step_counts.items():
                counts[name] += value
            candidates = add_scored(score_questions(client, to_evaluate, examples, config), step)
            extra = {
                "exemplar_row_ids": [e.row_id for e in exemplars],
                "exemplar_labels": [e.label for e in exemplars],
                "instructions_in_meta_prompt": n_shown,
                "calls": calls,
                **step_counts,
            }
            history.write(json.dumps(record(step, candidates, extra), ensure_ascii=False) + "\n")
            history.flush()

    top = ranking(entries, config.n_top_candidates)
    summary = {
        "method": METHOD,
        "category": category,
        "seed": seed,
        "config": asdict(config),
        "n_train": len(examples),
        "p0_question": entries[0]["question"],
        "p0_score": entries[0]["score"],
        "top_candidates": [
            {"question": e["question"], "train_score": e["score"], "n_evals": e["n_evals"], "step": e["step"]} for e in top
        ],
        "best_question": top[0]["question"],
        "best_train_score": top[0]["score"],
        "best_step": top[0]["step"],
        "n_scored_instructions": len(entries),
        "scorer_evals": counts["scorer_evals"],
        "optimizer_calls": counts["optimizer_calls"],
        "optimizer_parse_failures": counts["parse_failures"],
        "optimizer_errors": counts["errors"],
        "duplicates_skipped": counts["duplicates"],
        "filtered_skipped": counts["filtered"],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    tmp_path = run_dir / "summary.json.tmp"
    tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(summary_path)
    return summary


def run_all(
    client: LLMClient,
    splits: Splits,
    categories: list[str],
    seeds: list[int],
    config: OproConfig,
    out_dir: Path,
    max_workers: int = 24,
) -> list[dict]:
    jobs = [(category, seed) for category in categories for seed in seeds]

    def job(item: tuple[str, int]) -> dict:
        category, seed = item
        try:
            return run_opro(client, splits, category, seed, config, out_dir)
        except Exception as err:
            return {"method": METHOD, "category": category, "seed": seed, "error": f"{type(err).__name__}: {err}"}

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        return list(pool.map(job, jobs))
