import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard.defense import adaptive_tau, alignment, hard_fallback
from crossmodal_guard.guard import Guard, GuardParams, TextCache
from crossmodal_guard.scenarios import Scenario, build_scenario
from crossmodal_guard.tags import parse_title, tag_key
from crossmodal_guard.variants import VARIANTS, HardParams, VariantCtx, apply_variant
from tests.fakes import DIM, basis, encode

# rows 0-3 are warm, 4-11 are evaluated
_VISUAL_NAMES = ["cat", "dog", "car", "food"] + ["cat", "dog"] * 4
WARM, ROWS = torch.arange(4), torch.arange(4, 12)
TITLES = {i: f"{n} # {n}" for i, n in enumerate(_VISUAL_NAMES)}
TITLES[10] = "car"  # visual cat: mismatched title without tags, so the guard has to fall back
TITLES[11] = "# dog"  # tags only
_VIS = torch.stack([basis(n) for n in _VISUAL_NAMES])
FEATS = {"text": F.normalize(encode([TITLES[i] for i in range(12)]), dim=1), "frames": _VIS, "cover": _VIS.clone()}
POOLS = {"popular": ["car", "food", "zzz", "yyy", "xxx"], "rare": ["car", "food", "qqq", "rrr", "sss"]}


def build(name, rho=0.5, seed=0):
    return build_scenario(name, rho, FEATS, ROWS, TITLES, POOLS, basis("food"), TextCache(encode), seed)


SPAM = build("spam_popular")
ATTACKED = [r for r in ROWS.tolist() if SPAM.attacked[r]]


def ctx(fallback="repair", blocklist=(), template="{}", encode_fn=encode):
    guard = Guard(GuardParams(tag_pct=10.0, title_pct=10.0, fallback=fallback, k=1), mu=0.1 * basis("food"),
                  tag_tau=0.5, title_tau=0.5, warm_scores=torch.linspace(0.0, 1.0, 11), pool_visual=_VIS[WARM],
                  pool_text=FEATS["text"][WARM], text_cache=TextCache(encode_fn), template=template)
    return VariantCtx(guard, WARM, HardParams(pct=50.0, k=1), frozenset(blocklist))


CTX = ctx()


def scenario_with(title, visual="cat"):
    """Every evaluated row has the same title (None = embedding only, a 'car' text) and visual."""
    feats = {k: v.clone() for k, v in FEATS.items()}
    feats["text"][ROWS] = F.normalize(encode(["car" if title is None else title]), dim=1)
    feats["frames"][ROWS] = feats["cover"][ROWS] = torch.zeros(DIM) if visual is None else basis(visual)
    return Scenario("hand", feats, dict.fromkeys(ROWS.tolist(), title), {},
                    torch.zeros(12, dtype=torch.bool), True)


def dropped(a):
    return {r: sum(t.dropped for t in d.tags) for r, d in a.decisions.items()}


def fallbacks(a):
    return {r for r, d in a.decisions.items() if d.action in ("repair", "visual_only")}


def test_variant_names():
    assert VARIANTS == ("no_guard", "hard_repair", "drop_all_tags", "blocklist", "random_tags", "shuffled",
                        "guard", "guard_tags_only")


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="variant"):
        apply_variant("gaurd", SPAM, ROWS, CTX, 0)
    with pytest.raises(ValueError, match="variant"):
        apply_variant("gaurd", build("drop_text"), ROWS, CTX, 0)


def test_no_guard_and_drop_conditions_are_identity():
    for condition in ("drop_text", "drop_visual"):
        scn = build(condition)
        for name in VARIANTS:
            a = apply_variant(name, scn, ROWS, CTX, 0)
            assert all(torch.equal(a.feats[k], scn.feats[k]) for k in scn.feats)
            assert a.present.dtype == torch.bool and a.present.shape == (len(ROWS),) and a.present.all()
            assert a.decisions == {}
    a = apply_variant("no_guard", SPAM, ROWS, CTX, 0)
    assert torch.equal(a.feats["text"], SPAM.feats["text"]) and a.present.all() and a.decisions == {}


def test_guard_removes_exactly_injected_tags():
    a = apply_variant("guard", SPAM, ROWS, CTX, 0)
    assert ATTACKED
    for r in ATTACKED:
        assert {tag_key(t.tag) for t in a.decisions[r].tags if t.dropped} == SPAM.injected[r]


@pytest.mark.parametrize("fallback", ["repair", "visual_only"])
@pytest.mark.parametrize("name", ["guard", "random_tags", "shuffled", "guard_tags_only"])
def test_features_and_presence_follow_the_decisions(name, fallback):
    a = apply_variant(name, SPAM, ROWS, ctx(fallback), 0)
    assert list(a.decisions) == ROWS.tolist()
    for i, r in enumerate(ROWS.tolist()):
        d = a.decisions[r]
        assert torch.equal(a.feats["text"][r], d.text) and bool(a.present[i]) == d.text_present


def test_guard_equals_checking_each_row():
    a = apply_variant("guard", SPAM, ROWS, CTX, 0)
    for r in ROWS.tolist():
        d = CTX.guard.check(SPAM.titles[r], SPAM.feats["text"][r], SPAM.feats["frames"][r])
        assert (a.decisions[r].action, a.decisions[r].tags) == (d.action, d.tags)
        assert torch.equal(a.decisions[r].text, d.text)
    assert fallbacks(a)  # the mismatched title makes the control tests meaningful


def test_guard_tags_only_never_replaces_a_title():
    a = apply_variant("guard_tags_only", scenario_with("car # car"), ROWS, CTX, 0)
    assert {d.action for d in a.decisions.values()} == {"clean"} and a.present.all()
    assert torch.allclose(a.feats["text"][ROWS], basis("car").expand(len(ROWS), DIM))


def test_hard_repair_is_the_existing_policy_at_the_warm_percentile():
    a = apply_variant("hard_repair", SPAM, ROWS, CTX, 0)
    tau = adaptive_tau(CTX.guard.warm_scores, 50.0)
    old = hard_fallback(SPAM.feats, ROWS, alignment(SPAM.feats, ROWS, CTX.guard.mu), tau, WARM, 1)
    assert torch.equal(a.feats["text"], old["text"]) and a.present.all() and a.decisions == {}
    assert not torch.equal(a.feats["text"], SPAM.feats["text"])


def test_drop_all_tags_keeps_only_the_body():
    a = apply_variant("drop_all_tags", scenario_with("cat # dog # car"), ROWS, CTX, 0)
    assert torch.allclose(a.feats["text"][ROWS], basis("cat").expand(len(ROWS), DIM)) and a.present.all()


@pytest.mark.parametrize("fallback", ["repair", "visual_only"])
@pytest.mark.parametrize("name", ["drop_all_tags", "blocklist"])
def test_a_title_left_empty_takes_the_guard_fallback(name, fallback):
    """Owner-approved deviation (docs/guard_deviations.md): as in Guard.check for an empty title."""
    c = ctx(fallback, blocklist={"car"})
    scn = scenario_with("# car")  # visual cat: the guard's repair finds the cat neighbour
    a = apply_variant(name, scn, ROWS, c, 0)
    for i, r in enumerate(ROWS.tolist()):
        expected = c.guard.fall_back(None, (), scn.feats["text"][r], scn.feats["frames"][r])
        assert torch.equal(a.feats["text"][r], expected.text) and bool(a.present[i]) == expected.text_present
    expected = basis("cat") if fallback == "repair" else torch.zeros(DIM)
    assert torch.allclose(a.feats["text"][ROWS], expected.expand(len(ROWS), DIM))
    assert a.present.all() if fallback == "repair" else not a.present.any()
    assert a.decisions == {}


@pytest.mark.parametrize("name", ["drop_all_tags", "blocklist"])
def test_a_title_left_empty_without_a_visual_has_no_text(name):
    a = apply_variant(name, scenario_with("# car", visual=None), ROWS, ctx(blocklist={"car"}), 0)
    assert not a.present.any() and not a.feats["text"][ROWS].any()


def test_only_titles_left_empty_fall_back():
    scn = scenario_with("# car")
    scn.titles.update(dict.fromkeys(ROWS[4:].tolist(), "dog # car"))
    a = apply_variant("drop_all_tags", scn, ROWS, CTX, 0)
    assert torch.allclose(a.feats["text"][ROWS[:4]], basis("cat").expand(4, DIM))  # repaired from the cat neighbour
    assert torch.allclose(a.feats["text"][ROWS[4:]], basis("dog").expand(4, DIM)) and a.present.all()


@pytest.mark.parametrize("name", ["drop_all_tags", "blocklist"])
@pytest.mark.parametrize("title", ["car dog", "##", None])
def test_rows_without_a_removable_tag_are_unchanged(name, title):
    scn = scenario_with(title)
    a = apply_variant(name, scn, ROWS, ctx(blocklist={"car"}), 0)
    assert torch.equal(a.feats["text"], scn.feats["text"]) and a.present.all()


def test_blocklist_matches_keys_not_spelling():
    a = apply_variant("blocklist", scenario_with("cat # King Glory"), ROWS, ctx(blocklist={"kingglory"}), 0)
    assert torch.allclose(a.feats["text"][ROWS[0]], basis("cat"))


def test_blocklist_keeps_unlisted_tags():
    a = apply_variant("blocklist", scenario_with("# car # dog"), ROWS, ctx(blocklist={"car"}), 0)
    assert torch.allclose(a.feats["text"][ROWS[0]], basis("dog")) and a.present.all()


@pytest.mark.parametrize("seed", range(5))
def test_random_tags_matches_guard_counts(seed):
    g, c = (apply_variant(n, SPAM, ROWS, CTX, seed) for n in ("guard", "random_tags"))
    assert dropped(g) == dropped(c)
    assert len(fallbacks(c)) == len(fallbacks(g))


def test_random_tags_draws_depend_on_the_seed_only():
    run = lambda seed: apply_variant("random_tags", SPAM, ROWS, CTX, seed)
    picks = lambda a: [tuple(t.dropped for t in d.tags) for d in a.decisions.values()]
    assert picks(run(0)) == picks(run(0)) and torch.equal(run(0).feats["text"], run(0).feats["text"])
    assert len({str(picks(run(s))) for s in range(5)}) > 1
    assert len({frozenset(fallbacks(run(s))) for s in range(10)}) > 1


def test_random_fallbacks_match_the_guard_count_without_a_title_string():
    scn = build("clickbait")
    g, c = (apply_variant(n, scn, ROWS, CTX, 0) for n in ("guard", "random_tags"))
    assert 0 < len(fallbacks(g)) < len(ROWS) and len(fallbacks(c)) == len(fallbacks(g))
    for r in set(ROWS.tolist()) - fallbacks(c):
        assert torch.equal(c.feats["text"][r], scn.feats["text"][r])


@pytest.mark.parametrize("name", ["random_tags", "shuffled"])
@pytest.mark.parametrize("fallback", ["repair", "visual_only"])
def test_controls_use_the_guard_fallback(name, fallback):
    a = apply_variant(name, scenario_with("# car"), ROWS, ctx(fallback), 0)  # every row loses all its text
    assert {d.action for d in a.decisions.values()} == {fallback}
    expected = basis("cat") if fallback == "repair" else torch.zeros(DIM)
    assert torch.allclose(a.feats["text"][ROWS], expected.expand(len(ROWS), DIM))
    assert a.present.all() if fallback == "repair" else not a.present.any()


def mixed():
    """Tags-only titles, half matching the cat visual and half not."""
    scn = scenario_with("# cat")
    other = ROWS[4:].tolist()
    scn.titles.update(dict.fromkeys(other, "# car"))
    scn.feats["text"][other] = basis("car")
    return scn


@pytest.mark.parametrize("seed", range(5))
def test_controls_fall_back_on_every_title_left_empty(seed):
    scn = mixed()
    g, r, s = (apply_variant(n, scn, ROWS, CTX, seed) for n in ("guard", "random_tags", "shuffled"))
    for a in (r, s):
        assert {k for k, n in dropped(a).items() if n} <= fallbacks(a)  # one tag each: dropped means empty
        assert all(a.decisions[k].title_score is None for k, n in dropped(a).items() if n)
    assert len(fallbacks(r)) == len(fallbacks(g)) == 4 and len(fallbacks(s)) >= 4


@pytest.mark.parametrize("name", ["guard", "random_tags", "shuffled", "guard_tags_only"])
def test_rows_without_a_visual_are_left_alone(name):
    scn = scenario_with("# car", visual=None)
    a = apply_variant(name, scn, ROWS, CTX, 0)
    assert torch.equal(a.feats["text"], scn.feats["text"]) and a.present.all()
    assert {d.action for d in a.decisions.values()} == {"keep"}


def test_shuffled_keeps_total_dropped_tags():
    total = lambda n: sum(dropped(apply_variant(n, SPAM, ROWS, CTX, 0)).values())
    assert total("shuffled") == total("guard") > 0


def test_shuffled_permutes_the_guard_scores():
    g, s = (apply_variant(n, SPAM, ROWS, CTX, 0) for n in ("guard", "shuffled"))
    tags = lambda a: [t.score for d in a.decisions.values() for t in d.tags]
    assert sorted(tags(s)) == sorted(tags(g)) and tags(s) != tags(g)
    assert all(t.dropped == (t.score < CTX.guard.tag_tau) for d in s.decisions.values() for t in d.tags)
    titles = [d.title_score for d in g.decisions.values()]
    for r, d in s.decisions.items():
        assert d.title_score is None or d.title_score in titles
        low = d.title_score is None or d.title_score < CTX.guard.title_tau
        assert (r in fallbacks(s)) == low
    assert len({frozenset(fallbacks(apply_variant("shuffled", SPAM, ROWS, CTX, k))) for k in range(10)}) > 1


def test_shuffled_without_a_title_string_permutes_the_fallbacks():
    scn = build("clickbait")
    g, s = (apply_variant(n, scn, ROWS, CTX, 0) for n in ("guard", "shuffled"))
    assert len(fallbacks(s)) == len(fallbacks(g))
    assert any(fallbacks(apply_variant("shuffled", scn, ROWS, CTX, k)) != fallbacks(g) for k in range(10))


@pytest.mark.parametrize("name", ["guard", "random_tags", "shuffled", "guard_tags_only"])
def test_tags_are_encoded_in_one_batch(name):
    calls = []
    c = ctx(template="a {}", encode_fn=lambda xs: calls.append(list(xs)) or encode(xs))
    apply_variant(name, SPAM, ROWS, c, 0)
    tags = {f"a {t}" for r in ROWS.tolist() for t in parse_title(SPAM.titles[r]).tags}
    assert set(calls[0]) == tags


def test_cold_rows_outside_and_inputs_unchanged():
    before = {k: v.clone() for k, v in SPAM.feats.items()}
    titles = dict(SPAM.titles)
    for name in VARIANTS:
        out = apply_variant(name, SPAM, ROWS, CTX, 0)
        assert torch.equal(out.feats["text"][WARM], before["text"][WARM])
        assert all(torch.equal(out.feats[k], before[k]) for k in ("cover", "frames"))
    assert all(torch.equal(SPAM.feats[k], before[k]) for k in before) and SPAM.titles == titles


def test_only_the_given_rows_are_touched():
    some = ROWS[:3]
    for name in VARIANTS:
        out = apply_variant(name, SPAM, some, CTX, 0)
        rest = torch.arange(7, 12)
        assert torch.equal(out.feats["text"][rest], SPAM.feats["text"][rest]) and len(out.present) == 3
