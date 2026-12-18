import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from polab.data import load_splits
from polab.evaluation import evaluate_all
from polab.llm import make_client
from polab.task import CATEGORIES

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", default="llama")
    parser.add_argument("--results", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--methods", nargs="+", default=["opro", "protegi"])
    parser.add_argument("--test-mode", default="full")
    parser.add_argument("--scorer-concurrency", type=int, default=128)
    args = parser.parse_args()
    load_dotenv(find_dotenv(usecwd=True))
    splits = load_splits(ROOT / "data")
    client = make_client(args.setup, ROOT / "cache" / "llm_cache.sqlite", scorer_concurrency=args.scorer_concurrency, optimizer_concurrency=4)
    t0 = time.monotonic()
    results = evaluate_all(client, splits, CATEGORIES, Path(args.results), args.seeds, args.test_mode, 0, tuple(args.methods))
    for cat, res in results.items():
        base = res["baseline"]["test"]["prevalence"]
        line = [f"{cat}: base F1 {base['f1']:.3f} rec {base['rec']:.3f}"]
        for method, runs in res["methods"].items():
            for run in runs:
                if run.get("missing"):
                    continue
                prev = run["test"]["prevalence"]
                line.append(f"{method} s{run['seed']} F1 {prev['f1']:.3f} rec {prev['rec']:.3f}")
        print(" | ".join(line), flush=True)
    print("elapsed_s", round(time.monotonic() - t0, 1))
    print(json.dumps(client.usage_report(), indent=2))
    client.close()


if __name__ == "__main__":
    main()
