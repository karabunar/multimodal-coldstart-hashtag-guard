import inspect

import pytest
import torch

from microlens_robustness.models.recommender import Recommender


@pytest.fixture
def feats():
    torch.manual_seed(0)
    return {m: torch.randn(10, 16) for m in ["text", "cover", "frames"]}


def make(mods, dim_in=16):
    return Recommender(mods, dim_in=dim_in, dim=8)


def test_shapes_and_weights_sum_to_one(feats):
    m = make(["text", "cover", "frames"])
    emb, w = m.item_embed(feats, torch.arange(4))
    assert emb.shape == (4, 8) and w.shape == (4, 3)
    assert torch.allclose(w.sum(1), torch.ones(4), atol=1e-5)


def test_text_scale_zero_removes_text_and_renormalises(feats):
    m = make(["text", "cover", "frames"])
    _, w = m.item_embed(feats, torch.arange(4), text_scale=torch.zeros(4))
    assert torch.all(w[:, 0] == 0) and torch.allclose(w.sum(1), torch.ones(4), atol=1e-5)


def test_unimodal_has_single_unit_weight(feats):
    m = make(["text"])
    emb, w = m.item_embed(feats, torch.arange(3))
    assert w.shape == (3, 1) and torch.all(w == 1)


def test_gate_does_not_take_alignment():
    assert "alignment" not in inspect.signature(Recommender.__init__).parameters
    assert "alignment" not in inspect.signature(Recommender.item_embed).parameters


def test_user_embed_and_score(feats):
    m = make(["text"])
    items, _ = m.item_embed(feats, torch.arange(10))
    u = m.user_embed([items[:3], items[3:5]])
    assert u.shape == (2, 8) and m.score(u, items).shape == (2, 10)
