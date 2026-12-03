import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard.defense import adaptive_tau, alignment, hub_mean
from crossmodal_guard.guard import Guard, GuardParams, TextCache
from tests.fakes import DIM, basis, encode

P = GuardParams(tag_pct=25.0, title_pct=25.0, fallback="repair", k=2)
TITLES = {0: "cat # cat", 1: "dog # dog # car", 2: "car # car", 3: "food # food", 4: "cat # dog", 5: "dog # food"}
WARM, COLD = torch.tensor([0, 1, 2, 3]), torch.tensor([4, 5])
_VIS = torch.stack([basis(n) for n in ("cat", "dog", "car", "food", "cat", "dog")])
FEATS = {"text": F.normalize(encode([TITLES[i] for i in range(6)]), dim=1), "frames": _VIS, "cover": _VIS.clone()}


def make(fallback):
    pool = torch.stack([basis("cat")] * 3 + [basis("car")] * 3)
    return Guard(GuardParams(tag_pct=10.0, title_pct=10.0, fallback=fallback, k=3), mu=torch.zeros(DIM),
                 tag_tau=0.5, title_tau=0.5, warm_scores=torch.ones(6), pool_visual=pool, pool_text=pool.clone(),
                 text_cache=TextCache(encode))


def run(title, fallback="repair", vis=basis("cat"), **kwargs):
    emb = F.normalize(encode([title]), dim=1)[0]
    return make(fallback).check(title, emb, vis, **kwargs)


def test_keep_returns_the_original_embedding():
    emb = F.normalize(encode(["cat # cat"]), dim=1)[0]
    d = make("repair").check("cat # cat", emb, basis("cat"))
    assert d.action == "keep" and torch.equal(d.text, emb) and not any(t.dropped for t in d.tags)


def test_mismatched_tag_is_removed():
    d = run("cat # cat # car")
    assert d.action == "clean" and [t.tag for t in d.tags if t.dropped] == ["car"]
    assert torch.allclose(d.text, basis("cat"))


def test_mismatched_title_falls_back():
    d = run("car # car")
    assert d.action == "repair" and torch.allclose(d.text, basis("cat")) and d.text_present
    v = run("car # car", "visual_only")
    assert v.action == "visual_only" and not v.text_present and not v.text.any()


def test_everything_dropped_and_no_body_does_not_encode_empty_string():
    assert run("# car").action == "repair"
    assert run("##").action == "repair"


def test_empty_title_falls_back_even_if_the_embedding_scores_well():
    d = make("repair").check("##", basis("cat"), basis("cat"))
    assert d.action == "repair" and d.title_score is None


def test_zero_visual_is_kept():
    d = run("car # car", vis=torch.zeros(DIM))
    assert d.action == "keep" and d.text_present and torch.equal(d.text, basis("car"))


def test_embedding_only_input_skips_tags():
    d = make("repair").check(None, basis("car"), basis("cat"))
    assert d.action == "repair" and d.tags == ()


def test_tags_only_mode_never_repairs():
    assert run("car # car", use_fallback=False).action == "clean"
    assert run("# car", use_fallback=False).action == "visual_only"
    assert run("car", use_fallback=False).action == "keep"


def test_scores_equal_to_the_thresholds_are_not_dropped():
    g = make("repair")
    g.tag_tau = g.title_tau = 1.0
    d = g.check("cat # cat", basis("cat"), basis("cat"))
    assert d.action == "keep" and d.title_score == 1.0 and [t.dropped for t in d.tags] == [False]


def test_tags_are_scored_through_the_template():
    g = make("repair")
    g.template = "car {}"
    d = g.check("cat # cat", basis("cat"), basis("cat"))
    assert d.tags[0].tag == "cat" and d.tags[0].score == pytest.approx(0.5 ** 0.5)


def test_score_text_is_hub_normalised_alignment():
    g = make("repair")
    g.mu = 0.5 * basis("car")
    s = g.score_text(torch.stack([basis("cat"), basis("car"), torch.zeros(DIM)]), basis("cat"))
    assert torch.allclose(s, torch.tensor([1.0, -0.5, 0.0]))


def test_unknown_fallback_is_rejected():
    with pytest.raises(ValueError):
        GuardParams(tag_pct=10.0, title_pct=10.0, fallback="mean")


def test_calibration_thresholds_are_warm_percentiles():
    g = Guard.calibrate(P, FEATS, WARM, TITLES, TextCache(encode))
    mu = hub_mean(FEATS, WARM)
    titles = alignment(FEATS, WARM, mu)
    pairs = [(0, "cat"), (1, "dog"), (1, "car"), (2, "car"), (3, "food")]
    tags = torch.cat([g.score_text(basis(t)[None], _VIS[row]) for row, t in pairs])
    assert torch.equal(g.mu, mu) and torch.equal(g.warm_scores, titles)
    assert g.title_tau == adaptive_tau(titles, 25.0) and g.tag_tau == pytest.approx(adaptive_tau(tags, 25.0))


def test_calibration_uses_only_warm_rows():
    a = Guard.calibrate(P, FEATS, WARM, TITLES, TextCache(encode))
    changed = {k: v.clone() for k, v in FEATS.items()}
    for v in changed.values():
        v[COLD] = torch.randn_like(v[COLD])
    titles = {**TITLES, 4: "car # car # car", 5: "food"}
    b = Guard.calibrate(P, changed, WARM, titles, TextCache(encode))
    assert (a.tag_tau, a.title_tau) == (b.tag_tau, b.title_tau) and torch.equal(a.mu, b.mu)
    assert torch.equal(a.pool_visual, b.pool_visual) and torch.equal(a.pool_text, b.pool_text)


def test_calibration_without_warm_tags_is_rejected():
    with pytest.raises(ValueError, match="hashtag"):
        Guard.calibrate(P, FEATS, WARM, {i: "cat" for i in range(6)}, TextCache(encode))


def test_text_cache_encodes_misses_in_chunks_of_256():
    calls = []
    cache = TextCache(lambda xs: calls.append(len(xs)) or encode(xs))
    texts = [f"{('cat', 'dog')[i % 2]} w{i}" for i in range(600)]
    out = cache(texts)
    assert calls == [256, 256, 88]
    assert torch.allclose(out, F.normalize(encode(texts), dim=1))


def test_text_cache_is_unbounded_by_default():
    cache = TextCache(encode)
    cache([f"cat w{i}" for i in range(300)])
    assert cache.max_size is None and len(cache) == 300


def test_bounded_text_cache_drops_the_least_recently_used_strings():
    calls = []
    cache = TextCache(lambda xs: calls.append(list(xs)) or encode(xs), max_size=2)
    cache(["cat", "dog"])
    cache(["cat"])  # "dog" is now the least recently used
    cache(["car"])
    assert len(cache) == 2
    cache(["cat", "car"])
    assert calls == [["cat", "dog"], ["car"]]  # both still cached
    cache(["dog"])
    assert calls[-1] == ["dog"] and len(cache) == 2


def test_bounded_text_cache_returns_the_same_embeddings_and_every_string_of_a_large_call():
    texts = [f"{('cat', 'dog', 'car')[i % 3]} w{i}" for i in range(10)] + ["cat w0"]
    bounded, unbounded = TextCache(encode, max_size=3), TextCache(encode)
    assert torch.equal(bounded(texts), unbounded(texts)) and len(bounded) == 3
    kept = list(bounded._cache.values())  # each kept row owns its memory, not the whole batch it came from
    assert all(e.untyped_storage().nbytes() == e.numel() * e.element_size() for e in kept)
    assert torch.equal(bounded(texts[:4]), unbounded(texts[:4]))


def test_text_cache_size_must_be_positive():
    with pytest.raises(ValueError, match="max_size"):
        TextCache(encode, max_size=0)
