import copy

import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard.model import Recommender, candidate_scores, user_matrix
from crossmodal_guard.recommenders import ContentKNN, GatedFusion
from tests.fakes import DIM, basis

MODS = ["text", "cover", "frames"]


def _model(mods):
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return Recommender(mods, dim_in=DIM, dim=4)


def _feats(seed):
    g = torch.Generator().manual_seed(seed)
    return {m: torch.randn(10, DIM, generator=g) for m in MODS}


MODEL, FEATS = _model(MODS), _feats(1)
ROWS = torch.tensor([6, 7, 8, 9])
ID2ROW = {i: i for i in range(10)}
HIST = [[0, 1], [2, 3, 4]]
_VIS = torch.stack([basis("cat"), basis("car"), basis("cat")])
F2 = {"text": _VIS.clone(), "cover": _VIS.clone(), "frames": _VIS.clone()}
MIXED = torch.tensor([True, False, True, False])

MAKERS = [lambda f: GatedFusion(MODEL, f, ID2ROW), lambda f: ContentKNN(f, ID2ROW)]


def _with_new_text(rows):
    other = {k: v.clone() for k, v in FEATS.items()}
    other["text"][rows] = torch.randn(len(rows), DIM, generator=torch.Generator().manual_seed(2))
    return other


def test_fusion_all_present_equals_existing_scoring():
    r = GatedFusion(MODEL, FEATS, ID2ROW)
    assert torch.equal(r.score(HIST, FEATS, ROWS, torch.ones(len(ROWS), dtype=bool)),
                       candidate_scores(MODEL, user_matrix(MODEL, FEATS, ID2ROW, HIST), FEATS, ROWS))


@pytest.mark.parametrize("make", MAKERS)
def test_absent_text_has_no_influence(make):
    r, present = make(FEATS), torch.zeros(len(ROWS), dtype=bool)
    other = _with_new_text(ROWS)
    a, b = r.score(HIST, FEATS, ROWS, present), r.score(HIST, other, ROWS, present)
    assert torch.allclose(a, b, atol=1e-6)


def test_fusion_absent_text_gets_zero_gate_weight():
    users = user_matrix(MODEL, FEATS, ID2ROW, HIST)
    with torch.no_grad():
        x = {m: FEATS[m][ROWS] for m in MODS}
        x["text"] = torch.zeros_like(x["text"])
        w = torch.softmax(MODEL.gate(torch.cat([x[m] for m in MODS], dim=1)), dim=1)
        w_cover, w_frames = w[:, 1:2], w[:, 2:3]  # text weight dropped, the other two renormalised
        item = (w_cover * MODEL.towers["cover"](x["cover"])
                + w_frames * MODEL.towers["frames"](x["frames"])) / (w_cover + w_frames)
    got = GatedFusion(MODEL, FEATS, ID2ROW).score(HIST, FEATS, ROWS, torch.zeros(len(ROWS), dtype=bool))
    assert torch.allclose(got, users @ item.T, atol=1e-6)


@pytest.mark.parametrize("make", MAKERS)
def test_presence_is_per_candidate(make):
    r = make(FEATS)
    mixed = r.score(HIST, FEATS, ROWS, MIXED)
    full = r.score(HIST, FEATS, ROWS, torch.ones(4, dtype=bool))
    none = r.score(HIST, FEATS, ROWS, torch.zeros(4, dtype=bool))
    assert mixed.shape == (len(HIST), len(ROWS))
    assert torch.allclose(mixed, torch.where(MIXED, full, none), atol=1e-6)
    assert not torch.allclose(full, none)


@pytest.mark.parametrize("make", MAKERS)
def test_histories_use_warm_features(make):
    r, present = make(FEATS), torch.ones(len(ROWS), dtype=bool)
    other = _with_new_text(torch.arange(5))  # rows used by HIST only
    assert torch.equal(r.score(HIST, FEATS, ROWS, present), r.score(HIST, other, ROWS, present))


@pytest.mark.parametrize("make", MAKERS)
def test_score_does_not_mutate_inputs(make):
    feats, rows, present = {k: v.clone() for k, v in FEATS.items()}, ROWS.clone(), MIXED.clone()
    make(feats).score(HIST, feats, rows, present)
    assert all(torch.equal(feats[m], FEATS[m]) for m in MODS)
    assert torch.equal(rows, ROWS) and torch.equal(present, MIXED)


@pytest.mark.parametrize("mods", [["frames"], ["cover", "frames"]])
def test_fusion_without_text_modality_ignores_presence(mods):
    model = _model(mods)
    expected = candidate_scores(model, user_matrix(model, FEATS, ID2ROW, HIST), FEATS, ROWS)
    assert torch.equal(GatedFusion(model, FEATS, ID2ROW).score(HIST, FEATS, ROWS, MIXED), expected)


def test_knn_ranks_matching_item_first():
    # history holds cat items only; candidates are [car, cat]
    s = ContentKNN(F2, ID2ROW).score([[0]], F2, torch.tensor([1, 2]), torch.ones(2, dtype=bool))
    assert s[0, 1] > s[0, 0]


def test_knn_matches_definition():
    unit = lambda x: F.normalize(x, dim=-1)
    item = unit(unit(FEATS["text"]) + unit(FEATS["frames"]))
    users = torch.stack([unit(item[h].mean(0)) for h in HIST])
    cand = torch.where(MIXED[:, None], item[ROWS], unit(FEATS["frames"][ROWS]))
    got = ContentKNN(FEATS, ID2ROW).score(HIST, FEATS, ROWS, MIXED)
    assert torch.allclose(got, users @ cand.T, atol=1e-6)


def test_knn_without_text_uses_visual_only():
    feats = {"cover": FEATS["cover"]}
    item = F.normalize(feats["cover"], dim=1)
    users = torch.stack([F.normalize(item[h].mean(0), dim=0) for h in HIST])
    got = ContentKNN(feats, ID2ROW).score(HIST, feats, ROWS, torch.ones(4, dtype=bool))
    assert torch.allclose(got, users @ item[ROWS].T, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("kind", ["fusion", "fusion-frames", "knn"])
def test_gpu_features_with_cpu_rows_and_presence(kind):
    gpu = {k: v.cuda() for k, v in FEATS.items()}

    def build(feats, device):
        if kind == "knn":
            return ContentKNN(feats, ID2ROW)
        model = _model(["frames"] if kind == "fusion-frames" else MODS)
        return GatedFusion(copy.deepcopy(model).to(device), feats, ID2ROW)

    got = build(gpu, "cuda").score(HIST, gpu, ROWS, MIXED)
    assert got.is_cuda
    assert torch.allclose(got.cpu(), build(FEATS, "cpu").score(HIST, FEATS, ROWS, MIXED), atol=1e-5)
