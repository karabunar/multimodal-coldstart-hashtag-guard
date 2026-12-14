import numpy as np
import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard.comparison import judge_comparison, required_comparison_keys
from crossmodal_guard.guard import TagScore, TextCache
from crossmodal_guard.soft_guard import SoftGuard, SoftGuardParams
from crossmodal_guard.scenarios import CORRUPTED, build_scenario
from crossmodal_guard.variants import HardParams, VariantCtx, _shuffled_drops, apply_variant
from tests.fakes import basis, encode

TITLES = {0: "cat # cat # food", 1: "dog # dog # food", 2: "car # car # food", 3: "food # food"}
WARM = torch.tensor([0, 1, 2, 3])
_VIS = torch.stack([basis(n) for n in ("cat", "dog", "car", "food")])
FEATS = {"text": F.normalize(encode([TITLES[i] for i in range(4)]), dim=1), "frames": _VIS, "cover": _VIS.clone()}


def make(**kwargs):
    params = SoftGuardParams(**{"tag_pct": 30.0, "title_pct": 30.0, "fallback": "repair", "k": 1, **kwargs})
    return SoftGuard.calibrate(params, FEATS, WARM, TITLES, TextCache(encode))


def check(guard, title, vis="cat"):
    return guard.check(title, F.normalize(encode([title]), dim=1)[0], basis(vis))


@pytest.mark.parametrize("bad", [{"freq_weight": -0.1}, {"min_tags": 0}, {"blend": 1.5}, {"blend": -0.1}])
def test_params_are_validated(bad):
    with pytest.raises(ValueError):
        SoftGuardParams(tag_pct=10.0, title_pct=10.0, fallback="repair", **bad)


def test_frequency_percentile_orders_tags_by_warm_count():
    g = make()
    unseen, once, often = g.frequency(["zebra", "Cat", "food"])
    assert unseen == 0.0 and unseen <= once < often <= 1.0


def test_frequency_weight_lowers_the_score_of_a_popular_tag_only():
    plain, weighted = make(), make(freq_weight=1.0)
    a, b = check(plain, "cat # food # zebra").tags, check(weighted, "cat # food # zebra").tags
    assert b[0].score < a[0].score                       # "food" is frequent among warm titles
    assert b[1].score == pytest.approx(a[1].score)       # "zebra" was never seen


def test_nothing_is_dropped_below_min_tags():
    g = make(min_tags=2)
    g.tag_tau = 0.5
    one = check(g, "cat # cat # car")
    assert one.action == "keep" and not any(t.dropped for t in one.tags)
    two = check(g, "cat # cat # car # dog")
    assert [t.tag for t in two.tags if t.dropped] == ["car", "dog"]


def test_blend_mixes_the_cleaned_title_with_the_neighbour_text():
    g = make(blend=0.5)
    g.tag_tau, g.title_tau = -10.0, 10.0
    d = check(g, "car")
    assert d.action == "repair" and d.text_present
    neighbour = FEATS["text"][0]  # the only visually nearest warm item of "cat"
    assert torch.allclose(d.text, F.normalize(0.5 * basis("car") + 0.5 * neighbour, dim=0))


def test_blend_uses_the_title_without_the_dropped_tags():
    g = make(blend=0.0)
    g.tag_tau, g.title_tau = 0.5, 10.0
    d = check(g, "cat # car")
    assert d.action == "repair" and torch.allclose(d.text, basis("cat"))


def test_full_blend_is_the_plain_repair():
    g = make(blend=1.0)
    g.title_tau = 10.0
    assert torch.allclose(check(g, "car").text, FEATS["text"][0])


def test_title_with_nothing_left_is_fully_repaired():
    g = make(blend=0.25)
    g.tag_tau = 10.0
    d = check(g, "# car")
    assert d.action == "repair" and torch.allclose(d.text, FEATS["text"][0])


def test_embedding_only_input_is_blended():
    g = make(blend=0.5)
    g.title_tau = 10.0
    d = g.check(None, basis("car"), basis("cat"))
    assert torch.allclose(d.text, F.normalize(0.5 * basis("car") + 0.5 * FEATS["text"][0], dim=0))


@pytest.mark.parametrize("k", [1, 2])
def test_spam_k_sets_the_number_of_injected_tags(k):
    pools = {"popular": ["dog", "car", "zebra"], "rare": ["yak"]}
    scn = build_scenario("spam_popular", 1.0, FEATS, WARM, TITLES, pools, basis("cat"), TextCache(encode), 0, spam_k=k)
    assert scn.injected and all(len(tags) == k for r, tags in scn.injected.items() if r == 3)
    assert all(len(tags) <= k for tags in scn.injected.values())


def test_shuffled_control_respects_min_tags():
    g = make(min_tags=2)
    g.tag_tau = 0.5
    assert g.flags([0.1, 0.9]) == [False, False] and g.flags([0.1, 0.2]) == [True, True]
    tags = {0: (TagScore("a", 0.1, False), TagScore("b", 0.9, False)),
            1: (TagScore("c", 0.9, False), TagScore("d", 0.9, False))}
    for seed in range(8):
        out = _shuffled_drops(g, tags, torch.Generator().manual_seed(seed))
        assert all(sum(t.dropped for t in own) != 1 for own in out.values())


@pytest.mark.parametrize("name", ["random_tags", "shuffled"])
def test_controls_blend_a_repaired_title(name):
    g = make(blend=0.0)
    g.title_tau = 10.0  # every item falls back; blend 0 must then keep its own cleaned title
    g.tag_tau = -10.0
    rows = torch.tensor([0, 1])
    scn = build_scenario("clean", 0.5, FEATS, rows, TITLES, {}, basis("cat"), g.text_cache, 0)
    out = apply_variant(name, scn, rows, VariantCtx(g, WARM, HardParams(1, 1), frozenset()), 0)
    assert torch.allclose(out.feats["text"][rows], FEATS["text"][rows], atol=1e-5)


def cells(values):
    """Every cell judge_comparison reads, with a constant per-user array; values overrides by (rec, variant, cond)."""
    return {k: {m: np.full(5, values.get(k[:3], 0.1)) for m in ("ndcg", "share", "share_clean")}
            for k in required_comparison_keys()}


def test_judge_v2_compares_with_the_first_version():
    assert judge_comparison(cells({}), 20)["c8"] is False
    better = {("R1", "guard", c): 0.2 for c in ("clean", *CORRUPTED)}
    out = judge_comparison(cells(better), 20)
    assert out["c8"] is True and out["c9"] is True and list(out) == [f"c{i}" for i in range(1, 10)]


def test_judge_v2_requires_every_cell():
    res = cells({})
    del res[("R1", "guard_v1", "clean", 0.0)]
    with pytest.raises(KeyError):
        judge_comparison(res, 20)
