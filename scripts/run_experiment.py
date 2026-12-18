import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from polab import opro, protegi
from polab.data import load_splits
from polab.llm import make_client
from polab.task import CATEGORIES

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", default="openrouter")
    parser.add_argument("--preset", default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--categories", nargs="+", default=CATEGORIES)
    parser.add_argument("--methods", nargs="+", default=["opro", "protegi"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--scorer-concurrency", type=int, default=96)
    parser.add_argument("--optimizer-concurrency", type=int, default=48)
    parser.add_argument("--mini", action="store_true")
    args = parser.parse_args()
    load_dotenv(find_dotenv(usecwd=True))
    out_dir = Path(args.out) if args.out else ROOT / "results" / args.setup / args.preset
    splits = load_splits(ROOT / "data")
    client = make_client(args.setup, ROOT / "cache" / "llm_cache.sqlite", scorer_concurrency=args.scorer_concurrency,
                         optimizer_concurrency=args.optimizer_concurrency)
    opro_config = opro.PRESETS.get(args.preset, opro.FULL)
    protegi_config = protegi.PRESETS.get(args.preset, protegi.FULL if args.preset.startswith("full") else protegi.LIGHT)
    if args.mini:
        opro_config = replace(opro_config, n_steps=1)
        protegi_config = replace(protegi_config, rounds=1, samples_per_eval=None, evals_per_candidate=5)
    jobs = {"opro": lambda: opro.run_all(client, splits, args.categories, args.seeds, opro_config, out_dir),
            "protegi": lambda: protegi.run_all(client, splits, args.categories, args.seeds, protegi_config, out_dir)}
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(args.methods)) as pool:
        futures = {m: pool.submit(jobs[m]) for m in args.methods}
        results = {}
        for method, future in futures.items():
            try:
                results[method] = future.result()
            except Exception as err:
                results[method] = [{"error": f"{type(err).__name__}: {err}"}]
    for method, runs in results.items():
        for r in runs:
            if "error" in r:
                print(method, r.get("category"), r.get("seed"), "ERROR", r["error"], flush=True)
            else:
                print(method, r["category"], r["seed"], "p0", round(r.get("p0_score", float("nan")), 3) if "p0_score" in r else "",
                      "best", r["top_candidates"][0]["train_score"], "evals", r["scorer_evals"], "opt", r["optimizer_calls"], flush=True)
    print("elapsed_s", round(time.monotonic() - t0, 1))
    print(json.dumps(client.usage_report(), indent=2))
    client.close()


if __name__ == "__main__":
    main()
