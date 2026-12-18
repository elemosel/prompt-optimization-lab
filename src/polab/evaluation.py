import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from polab.data import Splits, balanced_subset, full_split
from polab.llm import SCORER_MAX_TOKENS, LLMClient
from polab.task import BASELINE_QUESTIONS, Example, build_prompt, confusion, is_parseable, metrics, parse_label

METHODS = ("opro", "protegi")
VAL_NEG = 300


def predict(client: LLMClient, question: str, examples: list[Example]) -> tuple[list[int], int]:
    answers = client.complete_many(
        [build_prompt(e.text, question) for e in examples],
        temperature=0.0,
        max_tokens=SCORER_MAX_TOKENS,
    )
    return [parse_label(a) for a in answers], sum(not is_parseable(a) for a in answers)


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _f1(prec: float, rec: float) -> float:
    return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0


def test_examples(splits: Splits, category: str, mode: str, n_neg: int, seed: int = 42) -> tuple[list[Example], int]:
    examples = full_split(splits.test, category)
    negatives = [e for e in examples if e.label == 0]
    if mode == "full":
        return examples, len(negatives)
    if mode != "sampled":
        raise ValueError(f"unknown test mode {mode}")
    positives = [e for e in examples if e.label == 1]
    rng = random.Random(f"test-negatives-{category}-{seed}")
    return positives + rng.sample(negatives, min(n_neg, len(negatives))), len(negatives)


def prevalence_metrics(labels: list[int], preds: list[int], n_neg_total: int) -> dict:
    c = confusion(labels, preds)
    tp, fn, fp_s, tn_s = c["TP"], c["FN"], c["FP"], c["TN"]
    n_neg_sample = fp_s + tn_s
    fpr = fp_s / n_neg_sample if n_neg_sample else 0.0
    fp_est = fpr * n_neg_total
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp_est) if tp + fp_est > 0 else 0.0
    fpr_lo, fpr_hi = wilson(fp_s, n_neg_sample)
    prec_lo = tp / (tp + fpr_hi * n_neg_total) if tp + fpr_hi * n_neg_total > 0 else 0.0
    prec_hi = tp / (tp + fpr_lo * n_neg_total) if tp + fpr_lo * n_neg_total > 0 else 0.0
    return {
        "pos_n": tp + fn,
        "neg_n_total": n_neg_total,
        "neg_n_evaluated": n_neg_sample,
        "estimated": n_neg_sample < n_neg_total,
        "TP": tp,
        "FN": fn,
        "FP_evaluated": fp_s,
        "TN_evaluated": tn_s,
        "FP_est": fp_est,
        "rec": rec,
        "fpr": fpr,
        "fpr_ci95": [fpr_lo, fpr_hi],
        "prec": prec,
        "prec_ci95": [prec_lo, prec_hi],
        "f1": _f1(prec, rec),
        "f1_ci95": [_f1(prec_lo, rec), _f1(prec_hi, rec)],
        "prevalence": (tp + fn) / (tp + fn + n_neg_total) if tp + fn + n_neg_total else 0.0,
    }


def evaluate_test(client: LLMClient, splits: Splits, category: str, question: str, mode: str, n_neg: int) -> dict:
    examples, n_neg_total = test_examples(splits, category, mode, n_neg)
    preds, unparseable = predict(client, question, examples)
    labels = [e.label for e in examples]
    idx = balanced_subset(examples)
    return {
        "question": question,
        "mode": mode,
        "n_evaluated": len(examples),
        "unparseable": unparseable,
        "balanced": metrics([labels[i] for i in idx], [preds[i] for i in idx]),
        "prevalence": prevalence_metrics(labels, preds, n_neg_total),
        "fn_row_ids": [e.row_id for e, p in zip(examples, preds, strict=True) if e.label == 1 and p == 0],
        "fp_row_ids": [e.row_id for e, p in zip(examples, preds, strict=True) if e.label == 0 and p == 1],
    }


def validation_examples(splits: Splits, category: str, n_neg: int = VAL_NEG, seed: int = 42) -> tuple[list[Example], int]:
    examples = full_split(splits.val, category)
    positives = [e for e in examples if e.label == 1]
    negatives = [e for e in examples if e.label == 0]
    rng = random.Random(f"val-negatives-{category}-{seed}")
    return positives + rng.sample(negatives, min(n_neg, len(negatives))), len(negatives)


def evaluate_validation(client: LLMClient, splits: Splits, category: str, question: str) -> dict:
    val, n_neg_total = validation_examples(splits, category)
    preds, unparseable = predict(client, question, val)
    labels = [e.label for e in val]
    sample = metrics(labels, preds)
    result = prevalence_metrics(labels, preds, n_neg_total)
    result.update({"question": question, "unparseable": unparseable, "acc": sample["bal_acc"], "bal_acc": sample["bal_acc"]})
    return result


def select_on_validation(client: LLMClient, splits: Splits, category: str, questions: list[str]) -> tuple[dict, list[dict]]:
    rows = []
    for rank, question in enumerate(dict.fromkeys(questions)):
        row = evaluate_validation(client, splits, category, question)
        row["train_rank"] = rank
        rows.append(row)
    best = max(rows, key=lambda r: (r["f1"], r["bal_acc"], -r["train_rank"]))
    return best, rows


def load_summary(results_dir: Path, method: str, category: str, seed: int) -> dict | None:
    path = results_dir / method / category / f"seed{seed}" / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_category(
    client: LLMClient,
    splits: Splits,
    category: str,
    results_dir: Path,
    seeds: list[int],
    test_mode: str,
    n_neg: int,
    methods: tuple[str, ...] = METHODS,
) -> dict:
    baseline_q = BASELINE_QUESTIONS[category]
    out = {
        "category": category,
        "test_mode": test_mode,
        "n_neg": n_neg,
        "baseline": {
            "question": baseline_q,
            "validation": evaluate_validation(client, splits, category, baseline_q),
            "test": evaluate_test(client, splits, category, baseline_q, test_mode, n_neg),
        },
        "methods": {},
    }
    for method in methods:
        runs = []
        for seed in seeds:
            summary = load_summary(results_dir, method, category, seed)
            if summary is None:
                runs.append({"seed": seed, "missing": True})
                continue
            questions = [c["question"] for c in summary["top_candidates"]]
            best, rows = select_on_validation(client, splits, category, questions)
            runs.append(
                {
                    "seed": seed,
                    "train_top": summary["top_candidates"],
                    "validation": rows,
                    "selected": best["question"],
                    "test": evaluate_test(client, splits, category, best["question"], test_mode, n_neg),
                    "scorer_evals": summary.get("scorer_evals"),
                    "optimizer_calls": summary.get("optimizer_calls"),
                }
            )
        out["methods"][method] = runs
    return out


def evaluate_all(
    client: LLMClient,
    splits: Splits,
    categories: list[str],
    results_dir: Path,
    seeds: list[int],
    test_mode: str,
    n_neg: int,
    methods: tuple[str, ...] = METHODS,
) -> dict[str, dict]:
    eval_dir = results_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    def job(category: str) -> dict:
        result = evaluate_category(client, splits, category, results_dir, seeds, test_mode, n_neg, methods)
        (eval_dir / f"{category}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    with ThreadPoolExecutor(max_workers=len(categories)) as pool:
        return dict(zip(categories, pool.map(job, categories), strict=True))
