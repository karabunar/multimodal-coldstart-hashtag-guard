import csv
import json
from collections import Counter

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard import experiment
from crossmodal_guard.corrupt import make_prototype
from crossmodal_guard.data import save_feats, split_items
from crossmodal_guard.evaluation import auroc
from crossmodal_guard.experiment import Inputs, check_text_cache, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams, TextCache
from crossmodal_guard.scenarios import Scenario, build_scenario, tag_pools
from crossmodal_guard.visibility import tag_detection, tag_frequency, warm_tag_counts
from scripts import check_tag_auroc
from tests.fakes import DIM, basis, encode

ROWS = torch.arange(6)
TITLES = {i: "cat # cat" for i in range(6)}
VISUAL = torch.stack([basis("cat")] * 6)
FEATS = {"text": F.normalize(encode([TITLES[i] for i in range(6)]), dim=1), "frames": VISUAL, "cover": VISUAL.clone()}


def make_guard(template="{}"):
    return Guard(GuardParams(10.0, 10.0, "repair"), mu=torch.zeros(DIM), tag_tau=0.5, title_tau=0.5,
                 warm_scores=torch.ones(6), pool_visual=VISUAL, pool_text=FEATS["text"],
                 text_cache=TextCache(encode), template=template)


def scenario(titles, injected=None):
    return Scenario("spam_rare", FEATS, titles, injected or {}, torch.zeros(6, dtype=torch.bool), True)


def test_injected_foreign_tags_are_perfectly_detected():
    scn = build_scenario("spam_popular", 1.0, FEATS, ROWS, TITLES, {"popular": ["car", "dog"], "rare": []},
                         basis("food"), TextCache(encode), 0)
    y_score, y_true = tag_detection(make_guard(), scn, ROWS, VISUAL)
    assert y_true.sum() == 2 * len(ROWS) and len(y_true) == 3 * len(ROWS)
    assert auroc(y_score, y_true) == 1.0


def test_score_is_negated_alignment_and_a_repeated_key_counts_once_per_row():
    scn = scenario({0: "x # Big Cat # bigcat # car", 1: "# car"}, {0: frozenset({"car"})})
    y_score, y_true = tag_detection(make_guard(), scn, torch.tensor([0, 1]), VISUAL)
    # "Big Cat" = (unknown + cat) / sqrt(2) in the fake encoder; the second spelling is skipped
    assert np.allclose(y_score, [-(0.5 ** 0.5), 0.0, 0.0])
    assert y_true.tolist() == [False, True, False]


def test_tags_are_scored_through_the_guard_template():
    y_score, _ = tag_detection(make_guard("car {}"), scenario({0: "# cat"}), torch.tensor([0]), VISUAL)
    assert np.allclose(y_score, [-(0.5 ** 0.5)])


def test_warm_tag_counts_count_titles_not_occurrences_and_match_keys():
    titles = {0: "a # Big Cat # bigcat # car", 1: "# BIG CAT", 2: "no tags", 3: "# car"}
    assert warm_tag_counts(titles, [0, 1, 2]) == Counter({"bigcat": 2, "car": 1})


def test_frequency_detector_scores_the_same_tags_as_the_clip_detector():
    vis = VISUAL.clone()
    vis[3] = 0
    scn = scenario({0: "x # Big Cat # bigcat # car", 1: "# car # dog", 2: None, 3: "# car", 4: "plain"},
                   {0: frozenset({"car"}), 1: frozenset({"dog"})})
    counts = Counter({"car": 7, "bigcat": 2})
    clip_score, clip_true = tag_detection(make_guard(), scn, torch.arange(5), vis)
    freq_score, freq_true = tag_frequency(counts, scn, torch.arange(5), vis)
    assert freq_score.tolist() == [2, 7, 7, 0] and freq_true.tolist() == clip_true.tolist() == [False, True, False, True]
    assert len(clip_score) == 4
    empty_score, empty_true = tag_frequency(counts, scn, torch.tensor([2, 3, 4]), vis)
    assert len(empty_score) == len(empty_true) == 0


def test_the_gate_corrupts_with_the_val_seed_of_training_seed_0():
    assert check_tag_auroc.SEED == experiment.corruption_seed("val", 0) == 1000


def test_rows_without_title_tags_or_visual_contribute_nothing():
    vis = VISUAL.clone()
    vis[2] = 0
    scn = scenario({0: None, 1: "no tags", 2: "# car", 3: "# cat"})
    y_score, y_true = tag_detection(make_guard(), scn, torch.arange(4), vis)
    assert np.allclose(y_score, [-1.0]) and y_true.tolist() == [False]
    empty_score, empty_true = tag_detection(make_guard(), scn, torch.arange(2), vis)
    assert len(empty_score) == 0 and len(empty_true) == 0


IDS = [100 + i for i in range(80)]


def many_inputs():
    g = torch.Generator().manual_seed(0)
    feats = {k: F.normalize(torch.randn(80, DIM, generator=g), dim=1) for k in ("text", "cover", "frames")}
    titles = {r: f"cat # t{r:02d} # u{r:02d}" for r in range(80)}
    return Inputs(feats, IDS, {i: r for r, i in enumerate(IDS)}, titles, {r: r for r in range(80)}, [],
                  TextCache(encode))


def test_make_split_builds_rows_pools_and_prototype_from_warm_items():
    inputs = many_inputs()
    s = make_split(inputs, {"cold_frac": 0.2}, 3)
    assert (s.seed, s.warm, s.val, s.test) == (3, *split_items(IDS, 0.2, 3))
    for items, rows in ((s.warm, s.warm_rows), (s.val, s.val_rows), (s.test, s.test_rows)):
        assert rows.tolist() == sorted(i - 100 for i in items) and rows.device.type == "cpu"
    assert s.pools == tag_pools(inputs.titles_by_row, s.warm_rows.tolist())
    assert torch.equal(s.prototype, make_prototype(inputs.feats, s.warm_rows.tolist(), inputs.views_by_row))


def test_make_split_rejects_an_empty_tag_pool():
    inputs = many_inputs()
    inputs.titles_by_row.update({r: "cat # one" for r in range(80)})  # nothing ranks below the top 50
    with pytest.raises(AssertionError, match="pool"):
        make_split(inputs, {"cold_frac": 0.2}, 0)


def write_raw(tmp_path, cache_ids=(5, 7)):
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    raw.mkdir()
    with open(raw / "MicroLens-50k_titles.csv", "w", newline="") as f:
        csv.writer(f).writerows([["item", "title"], [7, "dog # dog"], [5, "cat # cat"]])
    (raw / "MicroLens-50k_likes_and_views.txt").write_text("5 1 10\n7 2 20\n")
    (raw / "MicroLens-50k_pairs.tsv").write_text("1\t5 7\n")
    emb = F.normalize(encode(["cat # cat", "dog # dog"]), dim=1)
    save_feats({"text": emb, "cover": emb.clone()}, list(cache_ids), str(cache))
    return {"paths": {"raw": str(raw), "cache": str(cache)}}


def test_load_inputs_keys_everything_by_row(tmp_path, monkeypatch):
    devices = []
    monkeypatch.setattr(experiment, "clip_encoders", lambda dev: devices.append(dev) or (encode, None))
    inputs = load_inputs(write_raw(tmp_path), "cpu")
    assert devices == ["cpu"] and inputs.ids == [5, 7] and inputs.id2row == {5: 0, 7: 1}
    assert inputs.titles_by_row == {0: "cat # cat", 1: "dog # dog"}
    assert inputs.views_by_row == {0: 10, 1: 20} and inputs.histories == [[5, 7]]
    assert set(inputs.feats) == {"text", "cover"}
    assert torch.allclose(inputs.text_cache(["dog # dog"])[0], inputs.feats["text"][1])


def test_load_inputs_rejects_a_stale_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "clip_encoders", lambda dev: (encode, None))
    with pytest.raises(AssertionError, match="cache"):
        load_inputs(write_raw(tmp_path, cache_ids=(5, 8)), "cpu")


def test_check_text_cache_compares_stored_features_with_fresh_encodings():
    inputs = many_inputs()
    inputs.titles_by_row[0] = " "  # cannot be encoded, so never sampled
    inputs.feats["text"] = F.normalize(encode([inputs.titles_by_row[r] or "x" for r in range(80)]), dim=1)
    max_abs, min_cos, n = check_text_cache(inputs, n=200)
    assert n == 79 and max_abs == pytest.approx(0.0, abs=1e-6) and min_cos == pytest.approx(1.0)
    inputs.feats["text"][1:] = basis("food")
    max_abs, min_cos, n = check_text_cache(inputs, n=10)
    assert n == 10 and max_abs > 0.5 and min_cos < 0.999


def gate_run(monkeypatch, aurocs):
    """Run the gate with the combined AUROC of each successive template forced to `aurocs`."""
    seen, left = [], iter(aurocs)

    def fake(inputs, split, template):
        seen.append(template)
        return {"combined": next(left)}
    monkeypatch.setattr(check_tag_auroc, "template_auroc", fake)
    return check_tag_auroc.gate(None, None), seen


@pytest.mark.parametrize("aurocs,template", [([0.65], "{}"), ([0.64, 0.7], "a video about {}"), ([0.5, 0.6], None)])
def test_gate_tries_the_alternative_template_only_below_the_threshold(monkeypatch, aurocs, template):
    result, seen = gate_run(monkeypatch, aurocs)
    assert seen == ["{}", "a video about {}"][:len(aurocs)]
    assert result == {"auroc": {t: {"combined": a} for t, a in zip(seen, aurocs)},
                      "template": template, "passed": template is not None}


def test_template_auroc_reports_both_spam_conditions_and_their_union():
    inputs = many_inputs()
    split = make_split(inputs, {"cold_frac": 0.2}, 0)
    out = check_tag_auroc.template_auroc(inputs, split, "{}")
    assert set(out) == {"combined", "spam_popular", "spam_rare"}
    assert all(0.0 <= v <= 1.0 for v in out.values())


@pytest.mark.parametrize("passed", [True, False])
def test_script_writes_the_gate_file_and_exits_nonzero_on_failure(tmp_path, monkeypatch, passed):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"paths: {{results: {tmp_path / 'out'}}}\ntune_split: 0\n")
    result = {"auroc": {}, "template": "{}" if passed else None, "passed": passed}
    monkeypatch.setattr(check_tag_auroc, "load_inputs", lambda c, d: None)
    monkeypatch.setattr(check_tag_auroc, "check_text_cache", lambda i: (0.0, 1.0, 200))
    monkeypatch.setattr(check_tag_auroc, "make_split", lambda i, c, s: None)
    monkeypatch.setattr(check_tag_auroc, "gate", lambda i, s: result)
    assert check_tag_auroc.main(["--config", str(cfg)]) == (0 if passed else 1)
    assert json.loads((tmp_path / "out" / "tag_gate.json").read_text()) == result


def test_script_stops_when_the_stored_text_features_do_not_match(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"paths: {{results: {tmp_path / 'out'}}}\ntune_split: 0\n")
    monkeypatch.setattr(check_tag_auroc, "load_inputs", lambda c, d: None)
    monkeypatch.setattr(check_tag_auroc, "check_text_cache", lambda i: (0.4, 0.8, 200))
    with pytest.raises(SystemExit, match="BLOCKED"):
        check_tag_auroc.main(["--config", str(cfg)])
    assert not (tmp_path / "out").exists()
