import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard.corrupt import clickbait, random_swap
from crossmodal_guard.evaluation import apply_condition
from crossmodal_guard.guard import TextCache
from crossmodal_guard.scenarios import CONDITIONS, CORRUPTED, build_scenario, tag_pools
from crossmodal_guard.tags import parse_title, tag_key
from tests.fakes import basis, encode


def setup():
    g = torch.Generator().manual_seed(0)
    feats = {k: F.normalize(torch.randn(20, 8, generator=g), dim=1) for k in ("text", "cover", "frames")}
    titles = {i: "cat # cat" for i in range(20)}
    pools = {"popular": [f"p{i}" for i in range(8)], "rare": [f"r{i}" for i in range(8)]}
    return feats, titles, pools


FEATS, TITLES, POOLS = setup()
ROWS = torch.arange(10)
NUMBERED = {i: f"cat # n{i}" for i in range(20)}  # every title names its own row, so donors are traceable
PROTOTYPE = basis("food")


def build(name, rho, titles=TITLES, pools=POOLS, feats=FEATS, seed=0):
    return build_scenario(name, rho, feats, ROWS, titles, pools, PROTOTYPE, TextCache(encode), seed)


def test_condition_names():
    assert CORRUPTED == ("spam_popular", "spam_rare", "clickbait", "random_swap")
    assert CONDITIONS == ("clean", *CORRUPTED, "drop_text", "drop_visual")


def test_spam_appends_five_pool_tags_and_records_them():
    s = build("spam_rare", rho=0.5)
    hit = [r for r in ROWS.tolist() if s.attacked[r]]
    assert len(hit) == 5
    for r in hit:
        assert len(s.injected[r]) == 5 and all(k.startswith("r") for k in s.injected[r])
        assert {tag_key(t) for t in parse_title(s.titles[r]).tags} >= s.injected[r]
        assert s.titles[r].startswith(TITLES[r] + " # ")
        assert torch.allclose(s.feats["text"][r], F.normalize(encode([s.titles[r]]), dim=1)[0])
        assert not torch.equal(s.feats["text"][r], FEATS["text"][r])
    assert set(s.injected) == set(hit) and set(s.titles) == set(ROWS.tolist()) and s.guard_on
    for r in set(range(20)) - set(hit):
        assert torch.equal(s.feats["text"][r], FEATS["text"][r])


def test_spam_never_repeats_a_tag_the_item_already_has_and_takes_all_of_a_small_pool():
    titles = {i: "x # Big Cat # dog" for i in range(20)}
    s = build("spam_popular", rho=1.0, titles=titles, pools={"popular": ["bigcat", "DOG", "car", "food"], "rare": []})
    assert all(s.injected[r] == frozenset({"car", "food"}) for r in ROWS.tolist())


def test_spam_with_nothing_to_add_keeps_title_and_embedding():
    titles = {i: "" for i in range(20)}
    s = build("spam_rare", rho=1.0, titles=titles, pools={"popular": [], "rare": []})
    assert all(s.titles[r] == "" and s.injected[r] == frozenset() for r in ROWS.tolist())
    assert torch.equal(s.feats["text"], FEATS["text"])


def test_spam_on_an_empty_title():
    s = build("spam_rare", rho=1.0, titles={i: "" for i in range(20)})
    assert all(s.titles[r].startswith("# r") and len(s.injected[r]) == 5 for r in ROWS.tolist())


def test_spam_is_deterministic_per_seed():
    assert build("spam_rare", 0.5, seed=3).titles == build("spam_rare", 0.5, seed=3).titles
    assert build("spam_rare", 1.0, seed=3).titles != build("spam_rare", 1.0, seed=4).titles


def test_clean_is_identity_and_input_is_never_mutated():
    before = {k: v.clone() for k, v in FEATS.items()}
    titles = dict(TITLES)
    s = build("clean", rho=0.5)
    assert not s.attacked.any() and s.titles[0] == TITLES[0] and s.injected == {} and s.guard_on
    assert torch.equal(s.feats["text"], before["text"])
    for name in CONDITIONS:
        build(name, rho=1.0)
    assert all(torch.equal(FEATS[k], before[k]) for k in FEATS) and TITLES == titles


@pytest.mark.parametrize("rho,seed", [(1.0, 0), (0.5, 3)])
def test_swap_title_matches_swapped_embedding(rho, seed):
    s = build("random_swap", rho=rho, titles=NUMBERED, seed=seed)
    old, mask = random_swap(FEATS, ROWS, rho, seed)
    assert torch.equal(s.feats["text"], old["text"]) and torch.equal(s.attacked, mask)
    for r in ROWS.tolist():
        donor = int(s.titles[r].split()[-1][1:])
        assert s.titles[r] == NUMBERED[donor] and (donor != r) == bool(s.attacked[r])
        assert torch.equal(FEATS["text"][donor], s.feats["text"][r])


def test_clickbait_uses_the_prototype_and_has_no_title():
    s = build("clickbait", rho=1.0)
    assert all(t is None for t in s.titles.values())
    half = build("clickbait", rho=0.5)
    old, mask = clickbait(FEATS, ROWS, PROTOTYPE, 0.5, 0)
    assert torch.equal(half.feats["text"], old["text"]) and torch.equal(half.attacked, mask)
    assert all((half.titles[r] is None) == bool(mask[r]) for r in ROWS.tolist())


@pytest.mark.parametrize("name", ["drop_text", "drop_visual"])
@pytest.mark.parametrize("keys", [("text", "cover", "frames"), ("text", "cover")])
def test_drop_conditions_match_the_existing_experiment_and_turn_guard_off(name, keys):
    feats = {k: FEATS[k] for k in keys}
    s = build(name, 0.5, feats=feats)
    old, mask = apply_condition(name, 0.5, feats, ROWS, {}, 0)
    assert not s.guard_on and s.injected == {} and torch.equal(s.attacked, mask)
    assert all(torch.equal(s.feats[k], old[k]) for k in keys)
    for r in ROWS.tolist():
        assert s.titles[r] == (None if name == "drop_text" and mask[r] else TITLES[r])


def test_unknown_condition_is_rejected():
    with pytest.raises(ValueError):
        build("hashtag_spam", 0.5)


def test_tag_pools_split_the_warm_ranking():
    titles = {i: f"# t{i:03d}" for i in range(600)} | {600: "# secret"}
    pools = tag_pools(titles, range(600))
    assert pools["popular"] == [f"t{i:03d}" for i in range(50)]
    assert pools["rare"] == [f"t{i:03d}" for i in range(50, 500)]


def test_text_cache_encodes_once_and_rejects_empty():
    calls = []
    c = TextCache(lambda xs: calls.append(list(xs)) or encode(xs))
    c(["cat", "dog"])
    c(["cat"])
    assert calls == [["cat", "dog"]]
    with pytest.raises(ValueError):
        c([""])


def test_text_cache_normalizes_keeps_order_and_dedups_within_a_call():
    calls = []
    c = TextCache(lambda xs: calls.append(list(xs)) or encode(xs))
    out = c(["cat dog", "car", "cat dog"])
    assert calls == [["cat dog", "car"]] and out.shape == (3, 8)
    assert torch.allclose(out[0], F.normalize(basis("cat") + basis("dog"), dim=0))
    assert torch.equal(out[0], out[2]) and torch.equal(out[1], basis("car"))
    out[1] = 0
    assert torch.equal(c(["car"])[0], basis("car"))
    with pytest.raises(ValueError):
        c(["new", "  "])
    assert len(calls) == 1
