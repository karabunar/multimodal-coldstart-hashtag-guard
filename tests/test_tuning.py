from functools import cache

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from crossmodal_guard import tuning
from crossmodal_guard.experiment import evaluate, make_split, train_models
from crossmodal_guard.guard import GuardParams
from crossmodal_guard.scenarios import CORRUPTED
from crossmodal_guard.tuning import (CLEAN_LIMIT, HARD_KS, HARD_OLD, HARD_PCTS, baseline, frozen_config, guard_settings,
                                     hard_settings, tune_grid, select, train_fusion)
from crossmodal_guard.variants import HardParams
from tests.test_experiment import CFG, tiny_inputs


def test_select_respects_clean_limit():
    g = pd.DataFrame({"clean_loss": [0.005, 0.03, 0.01], "objective": [0.05, 0.09, 0.06]})
    row, ok = select(g)
    assert ok and row.name == 2


def test_select_falls_back_to_smallest_loss():
    row, ok = select(pd.DataFrame({"clean_loss": [0.05, 0.02], "objective": [0.9, 0.1]}))
    assert not ok and row.name == 1


def test_select_counts_a_clean_gain_as_within_the_limit():
    row, ok = select(pd.DataFrame({"clean_loss": [-0.2, 0.011], "objective": [0.1, 0.9]}))
    assert ok and row.name == 0


@pytest.mark.parametrize("grid", [{"clean_loss": [], "objective": []},
                                  {"clean_loss": [float("nan"), 0.0], "objective": [0.1, 0.2]},
                                  {"clean_loss": [0.0, 0.0], "objective": [0.1, float("nan")]}])
def test_select_rejects_an_empty_or_incomplete_grid(grid):
    with pytest.raises(ValueError):
        select(pd.DataFrame(grid, dtype=float))


def test_grids_are_the_pre_registered_ones():
    guard = guard_settings()
    assert {(p.tag_pct, p.title_pct, p.fallback, p.k) for p in guard} == {
        (a, b, f, 10) for a in (5, 10, 20, 30, 40) for b in (5, 10, 20, 30, 40) for f in ("repair", "visual_only")}
    assert len(guard) == 50
    assert {(h.pct, h.k) for h in hard_settings()} == {(p, k) for p in (1, 5, 10, 20, 30, 40) for k in (5, 10, 20)}
    assert len(hard_settings()) == 18 and HARD_PCTS == (1, 5, 10, 20, 30, 40) and HARD_KS == (5, 10, 20)
    assert HARD_OLD == HardParams(40, 10) and CLEAN_LIMIT == 0.01


INPUTS = tiny_inputs()
SPLIT = make_split(INPUTS, CFG, 0)


@cache
def fusion_models():
    return {s: {"fusion": train_fusion(INPUTS, SPLIT, CFG, s)} for s in (0, 1)}


def test_train_fusion_equals_the_fusion_model_of_train_models():
    full = train_models(INPUTS, SPLIT, CFG, 1)["fusion"].state_dict()
    alone = fusion_models()[1]["fusion"].state_dict()
    assert full.keys() == alone.keys() and all(torch.equal(full[k], alone[k]) for k in full)


@pytest.mark.parametrize("variant", ["guard", "hard_repair"])
def test_tune_grid_reads_r1_on_cold_val_only(monkeypatch, variant):
    calls = []

    def spy(inputs, split, pool, *args, **kwargs):
        calls.append((pool, args))
        return evaluate(inputs, split, pool, *args, **kwargs)

    monkeypatch.setattr(tuning, "evaluate", spy)
    base = baseline(INPUTS, SPLIT, fusion_models(), "{}")
    settings = (guard_settings() if variant == "guard" else hard_settings())[:2]
    grid = tune_grid(INPUTS, SPLIT, fusion_models(), variant, settings, "{}", base)
    assert len(calls) == 3 and {pool for pool, _ in calls} == {"val"}
    for _, args in calls:  # models, params, hard, conditions, rhos, variants, recs, template
        assert args[3] == ("clean", *CORRUPTED) and args[4] == (0.5,) and args[6] == ("R1",)
    assert len(grid) == 2


def test_tune_grid_columns_follow_the_definitions():
    models = fusion_models()
    base = baseline(INPUTS, SPLIT, models, "{}")
    params = GuardParams(30, 40, "visual_only", 10)
    row = tune_grid(INPUTS, SPLIT, models, "guard", [params], "{}", base).iloc[0]
    res = evaluate(INPUTS, SPLIT, "val", models, params, HARD_OLD, ("clean", *CORRUPTED), (0.5,),
                   ("no_guard", "guard"), ("R1",), "{}")
    ndcg = lambda v, c: res[("R1", v, c, 0.0 if c == "clean" else 0.5)]["ndcg"].mean()
    assert (row.tag_pct, row.title_pct, row.fallback, row.k) == (30, 40, "visual_only", 10)
    for cond in CORRUPTED:
        assert row[cond] == pytest.approx(ndcg("guard", cond), abs=1e-12)
        assert base[cond] == pytest.approx(ndcg("no_guard", cond), abs=1e-12)
    assert row.clean_ndcg == pytest.approx(ndcg("guard", "clean"), abs=1e-12)
    assert row.objective == pytest.approx(np.mean([ndcg("guard", c) for c in CORRUPTED]), abs=1e-12)
    assert base["objective"] == pytest.approx(np.mean([ndcg("no_guard", c) for c in CORRUPTED]), abs=1e-12)
    clean = ndcg("no_guard", "clean")
    assert row.clean_loss == pytest.approx((clean - ndcg("guard", "clean")) / clean, abs=1e-12)
    assert base["clean_loss"] == 0.0 and row.feasible == (row.clean_loss <= CLEAN_LIMIT)


def test_tune_grid_applies_the_hard_setting():
    base = baseline(INPUTS, SPLIT, fusion_models(), "{}")
    grid = tune_grid(INPUTS, SPLIT, fusion_models(), "hard_repair", [HardParams(1, 5), HardParams(90, 1)], "{}", base)
    assert list(grid.pct) == [1, 90] and list(grid.k) == [5, 1]
    assert grid.clean_ndcg[0] != grid.clean_ndcg[1]


def test_frozen_config_holds_plain_yaml_values():
    guard = pd.DataFrame([{"tag_pct": 20, "title_pct": 5, "fallback": "repair", "k": 10, "objective": 0.1}]).iloc[0]
    hard = pd.DataFrame([{"pct": 30, "k": 20, "objective": 0.1}]).iloc[0]
    out = frozen_config(guard, hard, "{}", True, False)
    assert yaml.safe_load(yaml.safe_dump(out)) == {
        "guard": {"tag_pct": 20, "title_pct": 5, "fallback": "repair", "k": 10}, "hard": {"pct": 30, "k": 20},
        "hard_old": {"pct": 40, "k": 10}, "template": "{}", "feasible": {"guard": True, "hard": False}}
    GuardParams(**out["guard"]), HardParams(**out["hard"])
    assert HardParams(**out["hard_old"]) == HARD_OLD
