import numpy as np
import pandas as pd
import pytest

from crossmodal_guard import tuning_strict
from crossmodal_guard.tuning_strict import KEYS, measure, row_for, select, settings, summarise
from scripts.confirm import judge_strict, main as confirm_main
from tests.test_tuning import INPUTS, SPLIT, fusion_models


def test_grid_and_splits():
    grid = settings()
    assert len(grid) == 32 and len({tuple(getattr(p, k) for k in KEYS) for p in grid}) == 32
    assert not set(tuning_strict.SPLITS) & {1, 2, 3, 4, 9, 10}  # confirmation splits are never tuned on


def test_measure_and_row():
    params = settings()[0]
    got = measure(INPUTS, SPLIT, fusion_models(), "guard", params, "{}")
    base = measure(INPUTS, SPLIT, fusion_models(), "no_guard", params, "{}")
    row = row_for(7, params, got, base)
    for rec in ("R1", "R2"):
        clean = base[(rec, "clean")]
        assert row[f"{rec}_clean_loss"] == pytest.approx((clean - got[(rec, "clean")]) / clean)
    assert row["objective"] == pytest.approx(
        np.mean([v for (r, c), v in got.items() if r == "R1" and c != "clean"]))


def frame(r1, r2, objectives):
    """Per setting a (split 0, split 5) pair of R1 losses, R2 losses and objectives."""
    return pd.DataFrame([{**dict.fromkeys(KEYS, i), "split": s, "R1_clean_loss": a[j], "R2_clean_loss": b[j],
                          "objective": o[j]}
                         for i, (a, b, o) in enumerate(zip(r1, r2, objectives)) for j, s in enumerate((0, 5))])


def test_select_limits_both_recommenders_on_every_split():
    rows = frame([(0.0, 0.0), (0.0, 0.03), (0.0, 0.0)], [(0.0, 0.0), (0.0, 0.0), (0.03, -0.1)],
                 [(0.1, 0.1), (0.9, 0.9), (0.8, 0.8)])
    row, ok = select(summarise(rows))
    assert ok and row["tag_pct"] == 0  # the better objectives break a worst-split limit


def test_select_falls_back_to_the_smallest_worst_losses():
    rows = frame([(0.05, 0.05), (0.03, 0.03)], [(0.1, 0.1), (0.05, 0.05)], [(0.9, 0.9), (0.1, 0.1)])
    row, ok = select(summarise(rows))
    assert not ok and row["tag_pct"] == 1


def test_summarise_leaves_out_unfinished_settings_and_select_rejects_empty():
    rows = frame([(0.0, 0.0)] * 2, [(0.0, 0.0)] * 2, [(0.1, 0.1)] * 2).iloc[:-1]
    assert list(summarise(rows)["tag_pct"]) == [0]
    with pytest.raises(ValueError):
        select(summarise(rows).iloc[:0])


def results(guard_shift):
    """Per-user results where the guard differs from no_guard by `guard_shift` in every cell."""
    res = {}
    for rec in ("R1", "R2"):
        for cond in ("clean", "spam_popular", "spam_rare", "clickbait", "random_swap"):
            for rho in ((0.0,) if cond == "clean" else (0.1, 0.5)):
                base = np.linspace(0.4, 0.6, 50)
                share = 0.3 if cond == "clickbait" else 0.05
                res[(rec, "no_guard", cond, rho)] = {"ndcg": base, "share": np.full(50, share),
                                                     "share_clean": np.full(50, 0.1)}
                res[(rec, "guard", cond, rho)] = {"ndcg": base + guard_shift,
                                                  "share": np.full(50, share - guard_shift),
                                                  "share_clean": np.full(50, 0.1)}
    return res


def test_judge_criteria():
    assert judge_strict(results(0.01), 100) == dict.fromkeys(("V1", "V2", "V3", "V4", "V5"), True)
    assert judge_strict(results(-0.1), 100) == dict.fromkeys(("V1", "V2", "V3", "V4", "V5"), False)


@pytest.mark.parametrize("argv", [["--version", "3", "--resume"], ["--version", "2", "--epochs", "1"],
                                  ["--version", "1", "--transfer"], ["--version", "2", "--transfer", "--dry-run"]])
def test_confirm_refuses_an_option_the_version_would_ignore(argv):
    with pytest.raises(SystemExit):
        confirm_main(argv)
