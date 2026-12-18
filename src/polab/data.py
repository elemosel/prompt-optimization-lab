from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from polab.task import CATEGORIES, Example

EXPECTED_DOCS = (40, 40, 20)
EXPECTED_SENTENCES = (8354, 8279, 3784)


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_splits(data_dir: Path) -> Splits:
    df = pd.read_csv(data_dir / "tos_dataset.csv")

    def select(name: str) -> pd.DataFrame:
        row_ids = pd.read_csv(data_dir / f"claudette_{name}.tsv", sep="\t")["Unnamed: 0"]
        return df.loc[df["Unnamed: 0"].isin(row_ids)]

    splits = Splits(select("train"), select("val"), select("test"))
    docs = tuple(s["document"].nunique() for s in (splits.train, splits.val, splits.test))
    sentences = tuple(len(s) for s in (splits.train, splits.val, splits.test))
    if docs != EXPECTED_DOCS or sentences != EXPECTED_SENTENCES:
        raise ValueError(f"unexpected split sizes: docs {docs}, sentences {sentences}")
    return splits


def sample_dataset(
    df: pd.DataFrame,
    category: str | None = None,
    df_neg: pd.DataFrame | None = None,
    balance: bool = True,
    random_negatives: bool = False,
    max_pos_n: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    flag = category if category is not None else "label"
    pos_dset = df.loc[df[flag] == 1]
    if max_pos_n is not None and max_pos_n < len(pos_dset):
        pos_dset = pos_dset.sample(max_pos_n, random_state=seed)
    if random_negatives:
        neg_pool = df_neg if df_neg is not None else df
        neg_pool = neg_pool.loc[neg_pool[flag] == 0]
        if balance:
            neg_dset = neg_pool.sample(min(len(pos_dset), len(neg_pool)), random_state=seed)
        else:
            neg_dset = neg_pool
    elif df_neg is not None:
        neg_dset = df_neg
    else:
        raise ValueError("Allow random negatives (random_negatives=True) or give df_neg.")
    return pos_dset, neg_dset


def to_examples(pos_dset: pd.DataFrame, neg_dset: pd.DataFrame) -> list[Example]:
    pos = [Example(int(r["Unnamed: 0"]), str(r["text"]), 1) for _, r in pos_dset.iterrows()]
    neg = [Example(int(r["Unnamed: 0"]), str(r["text"]), 0) for _, r in neg_dset.iterrows()]
    return pos + neg


def optimization_set(splits: Splits, category: str, max_pos_n: int = 50, seed: int = 42) -> list[Example]:
    pos, neg = sample_dataset(splits.train, category, random_negatives=True, max_pos_n=max_pos_n, seed=seed)
    return to_examples(pos, neg)


def validation_set(splits: Splits, category: str, seed: int = 42) -> list[Example]:
    pos, neg = sample_dataset(splits.val, category, random_negatives=True, max_pos_n=None, seed=seed)
    return to_examples(pos, neg)


def full_split(df: pd.DataFrame, category: str) -> list[Example]:
    return [Example(int(r["Unnamed: 0"]), str(r["text"]), int(r[category])) for _, r in df.iterrows()]


def balanced_subset(examples: list[Example], seed: int = 42) -> list[int]:
    frame = pd.DataFrame({"i": range(len(examples)), "label": [e.label for e in examples]})
    pos = frame.loc[frame["label"] == 1]
    neg = frame.loc[frame["label"] == 0].sample(len(pos), random_state=seed)
    return [int(i) for i in pos["i"]] + [int(i) for i in neg["i"]]


def category_counts(splits: Splits) -> pd.DataFrame:
    rows = []
    for c in CATEGORIES:
        rows.append(
            {
                "category": c,
                "train_pos": int(splits.train[c].sum()),
                "val_pos": int(splits.val[c].sum()),
                "test_pos": int(splits.test[c].sum()),
                "test_n": len(splits.test),
            }
        )
    return pd.DataFrame(rows)
