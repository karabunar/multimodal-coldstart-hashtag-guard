import pandas as pd
import pytest

from crossmodal_guard import tuning_pooled
from crossmodal_guard.tuning_pooled import KEYS, measure, row_for, select, settings, summarise
from tests.test_tuning import INPUTS, SPLIT, fusion_models


def test_grid_and_splits():
    grid = settings()
    assert len(grid) == 108 and len({tuple(getattr(p, k) for k in KEYS) for p in grid}) == 108
    assert not set(tuning_pooled.SPLITS) & {1, 2, 3, 4}


def test_measure_and_row():
    params = settings()[0]
    got = measure(INPUTS, SPLIT, fusion_models(), "guard", params, "{}")
    base = measure(INPUTS, SPLIT, fusion_models(), "no_guard", params, "{}")
    row = row_for(0, params, got, base)
    assert set(got) == set(base) == set(tuning_pooled.CONDITIONS)
    assert row["clean_loss"] == pytest.approx((base["clean"] - got["clean"]) / base["clean"])
    assert row["objective"] == pytest.approx(sum(v for c, v in got.items() if c != "clean") / 4)


def frame(losses, objectives):
    """losses/objectives: per setting a (split 0, split 5) pair."""
    return pd.DataFrame([{**dict.fromkeys(KEYS, i), "split": s, "clean_loss": loss[j], "objective": obj[j]}
                         for i, (loss, obj) in enumerate(zip(losses, objectives)) for j, s in enumerate((0, 5))])


def test_select_applies_the_mean_and_the_worst_split_limit():
    summary = summarise(frame([(0.0, 0.01), (-0.03, 0.025), (0.02, 0.02)], [(0.1, 0.1), (0.9, 0.9), (0.8, 0.8)]))
    row, ok = select(summary)
    assert ok and row["tag_pct"] == 0


def test_select_falls_back_to_the_smallest_mean_loss():
    row, ok = select(summarise(frame([(0.05, 0.05), (0.03, 0.03)], [(0.9, 0.9), (0.1, 0.1)])))
    assert not ok and row["tag_pct"] == 1


def test_summarise_leaves_out_unfinished_settings():
    rows = frame([(0.0, 0.0), (0.0, 0.0)], [(0.1, 0.1), (0.2, 0.2)]).iloc[:-1]
    assert list(summarise(rows)["tag_pct"]) == [0]


def test_select_rejects_an_empty_summary():
    with pytest.raises(ValueError):
        select(summarise(frame([(0.0, 0.0)], [(0.1, 0.1)])).iloc[:0])
