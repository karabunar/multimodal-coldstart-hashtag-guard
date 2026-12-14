"""Tuning of guard v3 (the v2 class, a more conservative region and a stricter rule). Clean loss is limited for R1 and
for R2 on every tuning split: R2 is training-free and its cold-val loss matches its cold-test loss, R1's does not
(docs/results/val_test_gap.csv). Only pool "val" is read."""
from itertools import product

import numpy as np
import pandas as pd

from .experiment import Inputs, Split, evaluate
from .soft_guard import SoftGuard, SoftGuardParams
from .tuning import CONDITIONS, HARD_OLD, RHO

SPLITS = (0, 5, 6, 7, 8)  # 0, 5 and 6 have been seen by v2; 7 and 8 are new; 9 and 10 are kept for confirmation
TAG_PCTS = (10, 30)
TITLE_PCTS = (1, 5, 10, 20)
MIN_TAGS = (3, 4)
BLENDS = (0.25, 0.5)
FREQ_WEIGHT = 0.5
K = 10
SPLIT_LIMIT = 0.02  # largest relative clean NDCG@20 loss, per recommender, on every split
KEYS = ["tag_pct", "title_pct", "freq_weight", "min_tags", "blend"]
RECS = ("R1", "R2")


def settings() -> list[SoftGuardParams]:
    return [SoftGuardParams(tag, title, "repair", K, FREQ_WEIGHT, least, blend)
            for tag, title, least, blend in product(TAG_PCTS, TITLE_PCTS, MIN_TAGS, BLENDS)]


def measure(inputs: Inputs, split: Split, models: dict, variant: str, params: SoftGuardParams,
            template: str) -> dict[tuple[str, str], float]:
    """Mean cold-val NDCG@20 per (recommender, condition) under `variant`."""
    res = evaluate(inputs, split, "val", models, params, HARD_OLD, CONDITIONS, (RHO,), (variant,), RECS, template,
                   guard_cls=SoftGuard)
    return {(r, c): float(np.mean(res[(r, variant, c, 0.0 if c == "clean" else RHO)]["ndcg"]))
            for r in RECS for c in CONDITIONS}


def row_for(split_seed: int, params: SoftGuardParams, measured: dict, no_guard: dict) -> dict:
    out = {"split": split_seed, **{k: getattr(params, k) for k in KEYS}}
    for r in RECS:
        out[f"{r}_clean_loss"] = (no_guard[(r, "clean")] - measured[(r, "clean")]) / no_guard[(r, "clean")]
    out["objective"] = float(np.mean([measured[("R1", c)] for c in CONDITIONS if c != "clean"]))
    return out


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per setting measured on every split of `rows`; worst = largest clean loss over the splits."""
    n = rows["split"].nunique()
    out = rows.groupby(KEYS, sort=False).agg(
        splits=("split", "nunique"), R1_worst=("R1_clean_loss", "max"), R2_worst=("R2_clean_loss", "max"),
        R1_mean=("R1_clean_loss", "mean"), R2_mean=("R2_clean_loss", "mean"), objective=("objective", "mean")
    ).reset_index()
    return out[out["splits"] == n].reset_index(drop=True)


def select(summary: pd.DataFrame) -> tuple[pd.Series, bool]:
    """The highest objective among settings within SPLIT_LIMIT for R1 and R2 on every split; if none is, the one
    with the smallest sum of the two worst-split clean losses, and False."""
    if summary.empty or summary[["R1_worst", "R2_worst", "objective"]].isna().any().any():
        raise ValueError("the summary is empty or holds a missing value")
    within = summary[(summary["R1_worst"] <= SPLIT_LIMIT) & (summary["R2_worst"] <= SPLIT_LIMIT)]
    if len(within):
        return summary.loc[within["objective"].idxmax()], True
    return summary.loc[(summary["R1_worst"] + summary["R2_worst"]).idxmin()], False
