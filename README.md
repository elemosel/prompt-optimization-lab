# prompt-optimization-lab

OPRO (Yang et al., 2024) and ProTeGi (Pryzant et al., 2023) on the CLAUDETTE course data, IN2106 Legal NLP Lab, WS 2026/27.

Each of the 8 categories (A, CH, CR, J, LAW, LTD, TER, USE) is a binary task. Only the question inside the course prompt is optimized. Scorer: `meta-llama/llama-3.1-8b-instruct`, optimizer: `google/gemma-4-31b-it`, both via OpenRouter. Optimization pool: all training positives of a category plus as many random negatives (course `sample_dataset` with `max_pos_n=None`). Selection: best of the top 4 training candidates by F1 on the validation split at real prevalence. Test: balanced subset and the full test split.

## Setup

```
uv sync
```

- Course data: copy `claudette_train.tsv`, `claudette_val.tsv`, `claudette_test.tsv` and `tos_dataset.csv` into `data/`. The data is not part of this repository.
- Keys: `.env` with `OPENROUTER_API_KEY` (setup `llama`) or `MORPHEUS_API_KEY` (setup `morpheus`).

## Notebooks

| Notebook | Content |
|---|---|
| `notebooks/opro_original.ipynb` | OPRO with the defaults of the authors' code (PaLM-style meta-prompt, 3 exemplars, 500-character filter), preset `original` |
| `notebooks/protegi_original.ipynb` | ProTeGi with the defaults of the authors' code ("I wrote" edit prompt, brute-force selection), preset `original` |
| `notebooks/opro.ipynb` | Improved OPRO: preset `full_allpos` (no exemplars, structured output, resampling until 8 new questions, no length filter) or `full_allpos_qslot` (3 exemplars with `[QUESTION]` instead of `<INS>`) |
| `notebooks/protegi.ipynb` | Improved ProTeGi: preset `full_allpos` (structured output, "write" edit prompt, mixed error groups), 3 rounds |
| `notebooks/opro_metaprompt_search.ipynb` | Search behaviour of five OPRO meta-prompts with Gemma, without scoring |
| `notebooks/results.ipynb` | Result tables |

## Scripts

```
uv run --env-file .env python scripts/run_experiment.py --setup llama --preset full_allpos --methods opro protegi --seeds 0 --out results/llama/allpos
uv run --env-file .env python scripts/run_eval.py --results results/llama/allpos --methods opro protegi
```

All model answers are cached in `cache/llm_cache.sqlite`; reruns with the same settings reuse them.
