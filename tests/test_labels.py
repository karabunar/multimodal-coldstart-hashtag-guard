import json
import math
import types

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from crossmodal_guard.guard import Guard, GuardParams, TextCache
from crossmodal_guard.labels import (LABELS, agreement, json_text, read_marks, sample_marks, score_marks, sheet,
                                     tag_metrics, write_new)
from scripts import label_agreement
from tests.fakes import DIM, basis, encode

TITLES = {r: f"body {r} # a{r} # b{r}" for r in range(10)} | {
    10: "no tags here", 11: "x # Big Cat # bigcat # car", 12: "# #"}
ROWS = list(range(13))


def frame(labels, items=None, tags=None):
    n = len(labels)
    return pd.DataFrame({"item": items or list(range(n)), "tag": tags or ["t"] * n, "label": labels})


def test_sample_sizes_and_subset():
    c, h = sample_marks(TITLES, ROWS, n_items=5, n_human=4)
    assert c.item.nunique() == 5 and len(h) == 4
    assert set(zip(h.item, h.tag)) <= set(zip(c.item, c.tag)) and (c.label == "").all()


def test_sample_takes_every_tag_once_and_skips_untagged_items():
    c, h = sample_marks(TITLES, ROWS, n_items=11, n_human=3)
    assert set(c.item) == set(ROWS) - {10, 12}
    assert list(c[c.item == 11].tag) == ["Big Cat", "car"]  # "bigcat" has the same tag key as "Big Cat"
    assert list(c[c.item == 3].tag) == ["a3", "b3"]
    assert list(c.columns) == list(h.columns) == ["item", "tag", "label"] and (h.label == "").all()
    assert not c.duplicated(["item", "tag"]).any()


def test_sample_is_seeded():
    a, b = sample_marks(TITLES, ROWS, 5, 4, seed=1), sample_marks(TITLES, ROWS, 5, 4, seed=1)
    assert a[0].equals(b[0]) and a[1].equals(b[1])
    assert any(not sample_marks(TITLES, ROWS, 5, 4, seed=s)[0].equals(a[0]) for s in range(2, 6))


def test_human_subset_keeps_sheet_order():
    c, h = sample_marks(TITLES, ROWS, n_items=8, n_human=6, seed=3)
    order = {mark: i for i, mark in enumerate(zip(c.item, c.tag))}
    assert [order[m] for m in zip(h.item, h.tag)] == sorted(order[m] for m in zip(h.item, h.tag))


def test_sample_too_small():
    with pytest.raises(ValueError):
        sample_marks(TITLES, ROWS, n_items=12, n_human=1)  # only 11 items have tags
    with pytest.raises(ValueError):
        sample_marks(TITLES, ROWS, n_items=2, n_human=5)  # 2 items have 4 marks at most


def test_agreement():
    r = agreement(frame(["uyumlu", "uyumsuz", "uyumlu"]), frame(["uyumlu", "uyumsuz", "uyumlu"]))
    assert r["kappa"] == 1.0 and r["usable"]
    with pytest.raises(ValueError):
        agreement(frame([""]), frame(["uyumlu"]))


def test_agreement_value_on_the_human_subset():
    claude = frame(["uyumlu", "uyumlu", "uyumsuz", "uyumsuz", "genel"])
    human = frame(["uyumlu", "uyumsuz", "uyumsuz", "uyumsuz"], items=[0, 1, 2, 3])
    r = agreement(claude, human)  # observed 3/4, chance 1/2 -> kappa 1/2
    assert r["n"] == 4 and math.isclose(r["kappa"], 0.5) and not r["usable"] and math.isclose(r["observed"], 0.75)


def test_agreement_rejects_bad_marks():
    ok = frame(["uyumlu", "genel"])
    for human in (frame(["uyumlu", "maybe"]), frame(["uyumlu", " "]), frame(["uyumlu"], items=[7]),
                  frame(["uyumlu", "uyumlu"], items=[0, 0])):
        with pytest.raises(ValueError):
            agreement(ok, human)
    with pytest.raises(ValueError):
        agreement(frame(["uyumlu", "Uyumlu"]), frame(["uyumlu"]))


def test_agreement_strips_whitespace_and_single_category_is_not_usable():
    r = agreement(frame(["uyumlu ", "emin değil"]), frame([" uyumlu", "emin değil"]))
    assert r["kappa"] == 1.0
    r = agreement(frame(["genel", "genel"]), frame(["genel", "genel"]))
    assert math.isnan(r["kappa"]) and not r["usable"]


def test_tag_metrics():
    labels = pd.Series(["uyumsuz", "uyumsuz", "uyumlu", "uyumlu", "uyumlu", "genel", "emin değil"])
    scores = np.array([0.1, 0.5, 0.2, 0.6, 0.7, 0.0, 0.0])
    m = tag_metrics(labels, scores, tau=0.3)
    # dropped (score < tau): rows 0, 2, 5, 6 -> among labelled ones, 1 uyumsuz and 1 uyumlu
    assert m["n_pos"] == 2 and m["n_neg"] == 3 and m["counts"] == {l: n for l, n in zip(LABELS, (3, 2, 1, 1))}
    assert math.isclose(m["auroc"], 5 / 6)  # pairs (pos lower than neg): 0.1 < all 3, 0.5 < 0.6, 0.7 only
    assert math.isclose(m["precision"], 0.5) and math.isclose(m["recall"], 0.5)
    assert m["drop_rate"] == {"uyumlu": 1 / 3, "uyumsuz": 0.5, "emin değil": 1.0, "genel": 1.0}


def test_tag_metrics_without_both_classes():
    m = tag_metrics(pd.Series(["uyumlu", "genel"]), np.array([0.9, 0.0]), tau=0.5)
    assert math.isnan(m["auroc"]) and math.isnan(m["precision"]) and math.isnan(m["recall"])
    with pytest.raises(ValueError):
        tag_metrics(pd.Series(["uyumlu", ""]), np.array([0.9, 0.0]), tau=0.5)


def test_score_marks_uses_template_and_each_items_visual():
    guard = Guard(GuardParams(10.0, 10.0, "repair"), mu=torch.zeros(DIM), tag_tau=0.5, title_tau=0.5,
                  warm_scores=torch.ones(2), pool_visual=torch.eye(DIM), pool_text=torch.eye(DIM),
                  text_cache=TextCache(encode), template="a {}")
    visual = torch.stack([basis("cat"), basis("dog"), torch.zeros(DIM)])
    marks = frame(["", "", ""], items=[11, 12, 11], tags=["cat", "cat", "dog"])
    scores = score_marks(guard, marks, visual, {11: 0, 12: 1, 13: 2})
    # "a cat" = unknown word + cat, unit norm -> cos 1/sqrt(2) with its own visual, 0 otherwise
    assert np.allclose(scores, [2 ** -0.5, 0.0, 0.0])
    with pytest.raises(ValueError):
        score_marks(guard, frame([""], items=[13], tags=["cat"]), visual, {13: 2})  # no visual embedding


def test_sheet_layout_and_missing_frames():
    frames = [Image.new("RGB", (64, 36), c) for c in ("red", "green", "blue")]
    img = sheet(frames, item=5, title="a duck # food", tags=["food"], frame_size=(32, 18))
    assert img.width == 5 * 32 and img.height > 18
    assert img.getpixel((16, 9)) == (255, 0, 0) and img.getpixel((5 * 32 - 1, 0)) != (0, 0, 255)


def test_write_new_never_overwrites(tmp_path):
    path = tmp_path / "x.csv"
    first = frame(["uyumlu", "emin değil"])
    assert write_new(first, path)
    assert not write_new(frame([""]), path)
    assert read_marks(path).equals(first)


def test_read_marks_keeps_empty_labels(tmp_path):
    path = tmp_path / "x.csv"
    write_new(frame(["", "genel"]), path)
    got = read_marks(path)
    assert list(got.label) == ["", "genel"] and got.item.dtype == np.int64


def strict(text):
    def refuse(name):
        raise ValueError(f"not strict JSON: {name}")
    return json.loads(text, parse_constant=refuse)


def test_json_text_writes_null_for_nan_and_infinity():
    value = {"a": float("nan"), "b": [1.5, float("inf"), np.float64("-inf")], "c": {"d": "emin değil", "e": 2}}
    text = json_text(value)
    assert strict(text) == {"a": None, "b": [1.5, None, None], "c": {"d": "emin değil", "e": 2}}
    assert text.endswith("}\n") and "değil" in text


def test_label_agreement_writes_strict_json_with_null_for_an_unused_label(tmp_path, monkeypatch):
    marks = frame(["uyumlu", "uyumsuz", "uyumlu", "emin değil"], items=[1, 1, 2, 2], tags=["a", "b", "c", "d"])
    marks.to_csv(tmp_path / "human.csv", index=False)
    frame(["uyumlu"] * 4, items=[1, 1, 2, 2], tags=["a", "b", "c", "d"]).to_csv(tmp_path / "claude.csv", index=False)
    (tmp_path / "guard_frozen.yaml").write_text("guard: {tag_pct: 30, title_pct: 40, fallback: repair, k: 10}\n"
                                                "template: '{}'\n")
    guard = types.SimpleNamespace(tag_tau=0.5)
    inputs = types.SimpleNamespace(feats={}, titles_by_row={}, text_cache=None, id2row={1: 0, 2: 1})
    monkeypatch.setattr(label_agreement, "LABELS_DIR", tmp_path)
    monkeypatch.setattr(label_agreement, "load_config", lambda path: {})
    monkeypatch.setattr(label_agreement, "load_inputs", lambda cfg, device: inputs)
    monkeypatch.setattr(label_agreement, "check_text_cache", lambda inputs: (0.0, 1.0, 4))
    monkeypatch.setattr(label_agreement, "make_split", lambda inputs, cfg, seed: types.SimpleNamespace(
        test={1, 2}, warm_rows=torch.arange(0)))
    monkeypatch.setattr(label_agreement.Guard, "calibrate", lambda *args: guard)
    monkeypatch.setattr(label_agreement, "visual", lambda feats: None)
    monkeypatch.setattr(label_agreement, "score_marks", lambda g, m, v, ids: np.array([0.9, 0.1, 0.8, 0.2]))
    label_agreement.main(["--config", str(tmp_path / "guard.yaml")])
    result = strict((tmp_path / "result.json").read_text())
    assert result["labels_used"] == "human" and result["metrics"]["drop_rate"]["genel"] is None
    assert result["metrics"]["drop_rate"]["uyumsuz"] == 1.0 and result["agreement"]["kappa"] == 0.0
