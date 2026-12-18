import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from polab.data import Splits, optimization_set
from polab.opro import (
    PRESETS,
    START_TAG,
    STRUCTURED_META_PROMPT_TAIL,
    OproConfig,
    build_meta_prompt,
    instruction_md5,
    propose,
)
from polab.task import BASELINE_QUESTIONS, Example

STATES = (0, 5, 12)
TRIED_CAP = 40
NEAR_THRESHOLD = 0.9
TRIED_HEAD = "Instructions already tried (do not repeat them or minor rewordings of them):\n"
QUESTION_SLOT = "[QUESTION]"


@dataclass(frozen=True)
class Variant:
    name: str
    config: OproConfig
    show_tried: bool = False
    question_slot: bool = False


def variants() -> dict[str, Variant]:
    gpt_exemplars = replace(PRESETS["full"], name="gpt_exemplars", meta_prompt_style="gpt", num_exemplars=3,
                            structured_output=False)
    structured_exemplars = replace(gpt_exemplars, name="gpt_exemplars_question_slot", structured_output=True)
    v4 = PRESETS["full_allpos"]
    items = [
        Variant("M1_gpt_exemplars", gpt_exemplars),
        Variant("M2_palm_exemplars_original", PRESETS["original"]),
        Variant("M3_v4", v4),
        Variant("M4_v4_tried", v4, show_tried=True),
        Variant("M5_gpt_exemplars_question_slot", structured_exemplars, question_slot=True),
    ]
    return {v.name: v for v in items}


def load_history(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def trajectory_state(rows: list[dict], step: int) -> dict:
    scored = [c for row in rows if row["step"] <= step for c in row["candidates"]]
    entries = [{"question": c["question"], "score": c["score"]} for c in scored]
    proposed: list[str] = []
    for row in rows:
        if row["step"] > step:
            break
        if row["step"] == 0:
            proposed.extend(c["question"] for c in row["candidates"])
        for call in row.get("calls", []):
            if call.get("question"):
                proposed.append(call["question"])
    return {"step": step, "entries": entries, "proposed": proposed}


def fixed_exemplars(splits: Splits, category: str, n: int = 3, seed: int = 42) -> list[Example]:
    examples = optimization_set(splits, category, max_pos_n=None, seed=42)
    ids = sorted(random.Random(seed).sample(range(len(examples)), n))
    return [examples[i] for i in ids]


def shown_questions(entries: list[dict], config: OproConfig) -> set[str]:
    shown = sorted(entries, key=lambda e: e["score"])[-config.max_num_instructions :]
    return {
        e["question"]
        for e in shown
        if not config.old_instruction_score_threshold or e["score"] >= config.old_instruction_score_threshold
    }


def tried_lines(state: dict, config: OproConfig) -> list[str]:
    shown = shown_questions(state["entries"], config)
    unique: list[str] = []
    for question in state["proposed"]:
        if question not in shown and question not in unique:
            unique.append(question)
    return unique[-TRIED_CAP:]


def build_variant_prompt(variant: Variant, state: dict, exemplars: list[Example]) -> str:
    config = variant.config
    chosen = exemplars if config.num_exemplars else []
    prompt, _ = build_meta_prompt(state["entries"], chosen, config)
    if variant.question_slot:
        prompt = prompt.replace(f"\n{START_TAG}\n\nGround truth answer:", f"\n{QUESTION_SLOT}\n\nGround truth answer:")
    if variant.show_tried:
        lines = tried_lines(state, config)
        tail = STRUCTURED_META_PROMPT_TAIL
        block = "\n\n" + TRIED_HEAD + "\n".join(lines)
        prompt = prompt[: -len(tail)] + block + tail
    return prompt


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def is_near(a: str, b: str) -> bool:
    return SequenceMatcher(None, a, b).ratio() >= NEAR_THRESHOLD


def is_yes_no_drift(text: str) -> bool:
    low = text.lower()
    return "answer" in low and ("yes" in low or "no" in low)


def classify(calls: list[dict], history: list[str], start_question: str) -> list[dict]:
    reference = list(dict.fromkeys([*history, start_question]))
    ref_md5 = {instruction_md5(q) for q in reference}
    ref_norm = [normalize(q) for q in reference]
    earlier: list[str] = []
    earlier_norm: list[str] = []
    out = []
    for call in calls:
        text = call["question"]
        if call["status"] == "error":
            out.append({**call, "label": "error"})
            continue
        if not call["tagged"] or not text:
            out.append({**call, "label": "format_fail"})
            continue
        norm = normalize(text)
        if instruction_md5(text) in ref_md5:
            label = "exact_copy"
        elif any(is_near(norm, r) for r in ref_norm):
            label = "near_copy"
        elif norm in earlier_norm or any(is_near(norm, r) for r in earlier_norm):
            label = "within_dup"
        else:
            label = "novel"
        earlier.append(text)
        earlier_norm.append(norm)
        out.append({**call, "label": label})
    return out


LABELS = ("format_fail", "exact_copy", "near_copy", "within_dup", "novel", "error")


def cell_metrics(classified: list[dict]) -> dict:
    n = len(classified)
    metrics = {label: sum(c["label"] == label for c in classified) for label in LABELS}
    texts = [c["question"] for c in classified if c["label"] not in ("format_fail", "error")]
    metrics["n"] = n
    metrics["mean_words"] = sum(len(t.split()) for t in texts) / len(texts) if texts else 0.0
    metrics["yes_no_drift"] = sum(is_yes_no_drift(t) for t in texts)
    metrics["n_texts"] = len(texts)
    return metrics


def run_cell(client, variant: Variant, category: str, state: dict, history_all: list[str], exemplars: list[Example],
             n: int) -> dict:
    prompt = build_variant_prompt(variant, state, exemplars)
    config = replace(variant.config, instructions_per_step=n)
    calls = propose(client, prompt, f"{variant.name}/{category}", 0, state["step"], config)
    classified = classify(calls, history_all, BASELINE_QUESTIONS[category])
    return {
        "variant": variant.name,
        "category": category,
        "step": state["step"],
        "prompt": prompt,
        "proposals": classified,
        "metrics": cell_metrics(classified),
    }


def run_stage1(client, splits: Splits, root: Path, results_dir: Path, categories: list[str], variant_names: list[str],
               steps: tuple[int, ...], n: int = 16, run_name: str = "opro/{cat}/seed0", workers: int = 6,
               source: str = "full_opro_v4", out_name: str = "stage1") -> dict:
    t0 = time.monotonic()
    catalog = variants()
    jobs = []
    for category in categories:
        rows = load_history(root / "results" / "llama" / source / run_name.format(cat=category) / "history.jsonl")
        exemplars = fixed_exemplars(splits, category)
        for step in steps:
            state = trajectory_state(rows, step)
            for name in variant_names:
                jobs.append((catalog[name], category, state, exemplars))

    def work(job):
        variant, category, state, exemplars = job
        return run_cell(client, variant, category, state, state["proposed"], exemplars, n)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cells = list(pool.map(work, jobs))
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {"n_per_cell": n, "elapsed_s": round(time.monotonic() - t0, 1), "cells": cells}
    (results_dir / f"{out_name}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    cell_table(payload).to_csv(results_dir / f"{out_name}.csv", index=False)
    return payload


def cell_table(payload: dict) -> pd.DataFrame:
    rows = [{"variant": c["variant"], "category": c["category"], "step": c["step"], **c["metrics"]} for c in payload["cells"]]
    return pd.DataFrame(rows)


def aggregate(payload: dict) -> pd.DataFrame:
    table = cell_table(payload)
    sums = table.groupby("variant").agg(
        n=("n", "sum"),
        format_fail=("format_fail", "sum"),
        exact_copy=("exact_copy", "sum"),
        near_copy=("near_copy", "sum"),
        within_dup=("within_dup", "sum"),
        novel=("novel", "sum"),
        error=("error", "sum"),
        yes_no_drift=("yes_no_drift", "sum"),
        n_texts=("n_texts", "sum"),
    )
    words = table.assign(w=table["mean_words"] * table["n_texts"]).groupby("variant")["w"].sum()
    out = pd.DataFrame(index=sums.index)
    for col in ("format_fail", "exact_copy", "near_copy", "within_dup", "novel", "error"):
        out[f"{col}_rate"] = (sums[col] / sums["n"]).round(3)
    out["mean_words"] = (words / sums["n_texts"]).round(1)
    out["yes_no_drift_rate"] = (sums["yes_no_drift"] / sums["n_texts"]).round(3)
    out["n"] = sums["n"]
    return out.sort_values("novel_rate", ascending=False)
