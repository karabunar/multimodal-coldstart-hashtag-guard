"""Tuning of the second guard version on the cold-validation items of several tuning splits, so that the choice does
not rest on one noisy item pool. Only R1 and only pool "val" are read."""
from itertools import product

import numpy as np
import pandas as pd

from .experiment import Inputs, Split, evaluate
from .soft_guard import SoftGuard, SoftGuardParams
from .tuning import CONDITIONS, HARD_OLD, RHO

SPLITS = (0, 5, 6)  # 1 and 2 have been seen; 3 and 4 are kept for a confirmation run
TAG_PCTS = (10, 30)
FREQ_WEIGHTS = (0.0, 0.5, 1.0)
MIN_TAGS = (1, 3)
TITLE_PCTS = (5, 20, 40)
BLENDS = (0.25, 0.5, 1.0)
K = 10
MEAN_LIMIT = 0.01   # largest relative clean NDCG@20 loss, mean over the tuning splits
SPLIT_LIMIT = 0.02  # and on any single one of them
KEYS = ["tag_pct", "title_pct", "freq_weight", "min_tags", "blend"]


def settings() -> list[SoftGuardParams]:
    return [SoftGuardParams(tag, title, "repair", K, freq, least, blend)
            for tag, freq, least, title, blend in product(TAG_PCTS, FREQ_WEIGHTS, MIN_TAGS, TITLE_PCTS, BLENDS)]


def measure(inputs: Inputs, split: Split, models: dict, variant: str, params: SoftGuardParams,
            template: str) -> dict[str, float]:
    """Mean cold-val NDCG@20 of R1 per condition under `variant`."""
    res = evaluate(inputs, split, "val", models, params, HARD_OLD, CONDITIONS, (RHO,), (variant,), ("R1",), template,
                   guard_cls=SoftGuard)
    return {c: float(np.mean(res[("R1", variant, c, 0.0 if c == "clean" else RHO)]["ndcg"])) for c in CONDITIONS}


def row_for(split_seed: int, params: SoftGuardParams, measured: dict, no_guard: dict) -> dict:
    corrupted = [measured[c] for c in CONDITIONS if c != "clean"]
    return {"split": split_seed, **{k: getattr(params, k) for k in KEYS}, **measured,
            "clean_loss": (no_guard["clean"] - measured["clean"]) / no_guard["clean"],
            "objective": float(np.mean(corrupted))}


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per setting measured on every split of `rows`."""
    n = rows["split"].nunique()
    out = rows.groupby(KEYS, sort=False).agg(
        splits=("split", "nunique"), clean_loss=("clean_loss", "mean"), worst_clean_loss=("clean_loss", "max"),
        objective=("objective", "mean")).reset_index()
    return out[out["splits"] == n].reset_index(drop=True)


def select(summary: pd.DataFrame) -> tuple[pd.Series, bool]:
    """The highest objective within both clean limits; if none is within them, the smallest mean clean loss."""
    if summary.empty or summary[["clean_loss", "worst_clean_loss", "objective"]].isna().any().any():
        raise ValueError("the summary is empty or holds a missing value")
    within = summary[(summary["clean_loss"] <= MEAN_LIMIT) & (summary["worst_clean_loss"] <= SPLIT_LIMIT)]
    if len(within):
        return summary.loc[within["objective"].idxmax()], True
    return summary.loc[summary["clean_loss"].idxmin()], False
