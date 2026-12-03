from dataclasses import replace

import numpy as np
import pytest
import torch

from crossmodal_guard.experiment import evaluate
from crossmodal_guard.gallery import load_fusion, measure_gap, sample_gallery
from crossmodal_guard.guard import Guard
from tests.fakes import DIM
from tests.test_experiment import CFG, HARD, INPUTS, PARAMS, SEEDS, SPLIT, tiny_run, trained

CORRUPTED_CONDS = ("clean", "spam_popular", "spam_rare", "clickbait", "random_swap")


def test_with_pool_changes_only_the_neighbour_pool():
    guard = Guard.calibrate(PARAMS, INPUTS.feats, SPLIT.warm_rows, INPUTS.titles_by_row, INPUTS.text_cache)
    rows = SPLIT.warm_rows[:5]
    small = guard.with_pool(INPUTS.feats, rows)
    assert torch.equal(small.pool_text, INPUTS.feats["text"][rows]) and len(small.pool_visual) == 5
    assert torch.equal(small.pool_visual, INPUTS.feats["frames"][rows])
    assert (small.tag_tau, small.title_tau) == (guard.tag_tau, guard.title_tau) and small.mu is guard.mu
    assert len(guard.pool_visual) == len(SPLIT.warm_rows)  # the original is untouched


def test_sample_gallery_is_a_seeded_sorted_subset():
    a = sample_gallery(SPLIT.warm_rows, 10, 0)
    assert torch.equal(a, sample_gallery(SPLIT.warm_rows, 10, 0))
    assert not torch.equal(a, sample_gallery(SPLIT.warm_rows, 10, 1))
    assert len(set(a.tolist())) == 10 and set(a.tolist()) <= set(SPLIT.warm_rows.tolist())
    assert a.tolist() == sorted(a.tolist())
    with pytest.raises(ValueError):
        sample_gallery(SPLIT.warm_rows, len(SPLIT.warm_rows) + 1, 0)


def test_evaluate_pool_rows_limits_the_repair_search_to_those_rows():
    args = tiny_run(conditions=("random_swap",), variants=("no_guard", "guard"), recs=("R1",), pool="val")
    full = evaluate(*args)
    same = evaluate(*args, pool_rows=SPLIT.warm_rows)
    small = evaluate(*args, pool_rows=SPLIT.warm_rows[:3])
    key = lambda v: ("R1", v, "random_swap", 0.5)
    assert np.array_equal(full[key("guard")]["ndcg"], same[key("guard")]["ndcg"])
    assert np.array_equal(full[key("no_guard")]["ndcg"], small[key("no_guard")]["ndcg"])
    assert not np.array_equal(full[key("guard")]["ndcg"], small[key("guard")]["ndcg"])


def test_evaluate_rejects_a_pool_outside_the_warm_items():
    with pytest.raises(ValueError, match="warm"):
        evaluate(*tiny_run(conditions=("clean",), variants=("guard",), recs=("R1",), pool="val"),
                 pool_rows=SPLIT.test_rows[:3])


def gap(inputs=INPUTS, gallery=SPLIT.warm_rows[:3]):
    return measure_gap(inputs, SPLIT, {s: trained()[s] for s in SEEDS}, PARAMS, HARD, "{}", gallery, 50)


def test_measure_gap_reports_both_pools_for_clean_and_the_four_corruptions():
    out = gap()
    assert (out["pool"], out["rec"], out["metric"], out["rho"]) == ("val", "R1", "ndcg@20", 0.5)
    assert out["gallery_size"] == 3 and out["warm_size"] == len(SPLIT.warm_rows) and out["train_seeds"] == list(SEEDS)
    assert tuple(out["conditions"]) == CORRUPTED_CONDS and out["n_users"] > 0
    res = evaluate(*tiny_run(conditions=CORRUPTED_CONDS, variants=("no_guard", "guard"), recs=("R1",), pool="val"))
    for cond, row in out["conditions"].items():
        rho = 0.0 if cond == "clean" else 0.5
        assert row["full"] == pytest.approx(res[("R1", "guard", cond, rho)]["ndcg"].mean())
        assert row["no_guard"] == pytest.approx(res[("R1", "no_guard", cond, rho)]["ndcg"].mean())
        assert row["diff"] == pytest.approx(row["gallery"] - row["full"])
        assert row["rel"] == pytest.approx(row["diff"] / row["full"])
        assert row["ci"][0] <= row["diff"] <= row["ci"][1]


def test_measure_gap_with_every_warm_item_in_the_gallery_is_zero():
    assert all(row["diff"] == 0 for row in gap(gallery=SPLIT.warm_rows)["conditions"].values())


def test_measure_gap_never_reads_the_cold_test_items():
    feats = {k: v.clone() for k, v in INPUTS.feats.items()}
    for v in feats.values():
        v[SPLIT.test_rows] = float("nan")
    titles = {r: None if r in set(SPLIT.test_rows.tolist()) else t for r, t in INPUTS.titles_by_row.items()}
    assert gap(replace(INPUTS, feats=feats, titles_by_row=titles)) == gap()


def test_load_fusion_restores_the_saved_weights(tmp_path):
    model = trained()[0]["fusion"]
    torch.save(model.state_dict(), tmp_path / "split0_seed0_fusion.pt")
    loaded = load_fusion(tmp_path, 0, 0, CFG, DIM)
    assert not loaded.training
    assert all(torch.equal(a, b.cpu()) for a, b in zip(loaded.state_dict().values(), model.cpu().state_dict().values()))
    with pytest.raises(FileNotFoundError):
        load_fusion(tmp_path, 0, 1, CFG, DIM)
