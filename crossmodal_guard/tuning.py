"""Tuning of the guard layer and of hard_repair on the cold-validation items of the tuning split.

Only R1 and only pool "val" are read here. Both policies are tuned with the same objective (mean NDCG@20 over the
corrupted conditions at rho 0.5, averaged over the training seeds) under the same limit on the clean NDCG@20 loss."""
import numpy as np
import pandas as pd
import torch

from .data import train_examples
from .experiment import Inputs, Split, evaluate
from .guard import FALLBACKS, GuardParams
from .model import Recommender, train
from .scenarios import CORRUPTED
from .variants import HardParams

TAG_PCTS = TITLE_PCTS = (5, 10, 20, 30, 40)
GUARD_K = 10
HARD_PCTS = (1, 5, 10, 20, 30, 40)
HARD_KS = (5, 10, 20)
HARD_OLD = HardParams(40, 10)  # the setting of the earlier experiments, reported next to the re-tuned one
CLEAN_LIMIT = 0.01  # largest relative clean NDCG@20 loss a setting may cost
RHO = 0.5
CONDITIONS = ("clean", *CORRUPTED)


def select(grid: pd.DataFrame) -> tuple[pd.Series, bool]:
    """(row, feasible): the highest "objective" among the rows with "clean_loss" <= CLEAN_LIMIT; if there is none,
    the row with the smallest "clean_loss" and False. Ties go to the earlier row."""
    if grid.empty or grid[["clean_loss", "objective"]].isna().any().any():
        raise ValueError("the grid is empty or holds a missing clean_loss or objective")
    within = grid[grid["clean_loss"] <= CLEAN_LIMIT]
    if len(within):
        return grid.loc[within["objective"].idxmax()], True
    return grid.loc[grid["clean_loss"].idxmin()], False


def guard_settings() -> list[GuardParams]:
    return [GuardParams(tag, title, fallback, GUARD_K)
            for tag in TAG_PCTS for title in TITLE_PCTS for fallback in FALLBACKS]


def hard_settings() -> list[HardParams]:
    return [HardParams(pct, k) for pct in HARD_PCTS for k in HARD_KS]


def train_fusion(inputs: Inputs, split: Split, cfg, seed: int) -> Recommender:
    """The "fusion" model of experiment.train_models, without the single-modality models tuning never reads."""
    torch.manual_seed(seed)
    model = Recommender(list(cfg["modalities"]), inputs.feats["text"].shape[1], cfg["dim"])
    train(model, inputs.feats, train_examples(inputs.histories, split.warm), inputs.id2row, cfg, seed)
    return model


def baseline(inputs: Inputs, split: Split, models: dict, template: str) -> dict[str, float]:
    """The metrics of no_guard, with the same keys as a grid row."""
    return _measure(inputs, split, models, "no_guard", guard_settings()[0], HARD_OLD, template, None)


def tune_grid(inputs: Inputs, split: Split, models: dict, variant: str, settings, template: str,
              base: dict[str, float], report=lambda row: None) -> pd.DataFrame:
    """One row per setting of `variant` ("guard": GuardParams, "hard_repair": HardParams): the setting, its metrics
    and whether it is within the clean limit. `report` is called with each row as it is finished."""
    rows = []
    for setting in settings:
        guard, hard = (setting, HARD_OLD) if variant == "guard" else (guard_settings()[0], setting)
        # hard_repair reads only the guard's hub mean and warm title scores, which no GuardParams changes
        measured = _measure(inputs, split, models, variant, guard, hard, template, base["clean_ndcg"])
        rows.append({**vars(setting), **measured, "feasible": measured["clean_loss"] <= CLEAN_LIMIT})
        report(rows[-1])
    return pd.DataFrame(rows)


def _measure(inputs, split, models, variant, guard, hard, template, no_guard_clean) -> dict[str, float]:
    """Mean cold-val NDCG@20 of R1 under `variant`. clean_loss is relative to `no_guard_clean` (None: to itself)."""
    res = evaluate(inputs, split, "val", models, guard, hard, CONDITIONS, (RHO,), (variant,), ("R1",), template)
    ndcg = {c: float(np.mean(res[("R1", variant, c, 0.0 if c == "clean" else RHO)]["ndcg"])) for c in CONDITIONS}
    clean = ndcg.pop("clean")
    reference = clean if no_guard_clean is None else no_guard_clean
    return {"clean_ndcg": clean, "no_guard_clean_ndcg": reference, "clean_loss": (reference - clean) / reference,
            **ndcg, "objective": float(np.mean(list(ndcg.values())))}


def frozen_config(guard_row: pd.Series, hard_row: pd.Series, template: str, guard_ok: bool, hard_ok: bool) -> dict:
    """The content of configs/guard_frozen.yaml, as plain Python values."""
    return {"guard": {"tag_pct": int(guard_row["tag_pct"]), "title_pct": int(guard_row["title_pct"]),
                      "fallback": str(guard_row["fallback"]), "k": int(guard_row["k"])},
            "hard": {"pct": int(hard_row["pct"]), "k": int(hard_row["k"])},
            "hard_old": {"pct": int(HARD_OLD.pct), "k": int(HARD_OLD.k)},
            "template": template, "feasible": {"guard": bool(guard_ok), "hard": bool(hard_ok)}}
