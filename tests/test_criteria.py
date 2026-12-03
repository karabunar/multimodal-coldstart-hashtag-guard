import numpy as np
import pytest

from crossmodal_guard.criteria import combine, judge, required_keys
from crossmodal_guard.variants import VARIANTS

CORRUPTED = ("spam_popular", "spam_rare", "clickbait", "random_swap")
N_USERS = 300


def fake_results(guard=0.5, others=0.3, clean_guard=0.3, attack_raises=True, guard_share_drop=0.05):
    """Every cell judge() reads, for 300 users: one common base plus a constant per cell.
    At rho 0.1 no_guard's share exceeds share_clean by 0.1 if `attack_raises`; the guard's share is
    `guard_share_drop` below no_guard's."""
    base = np.random.default_rng(0).random(N_USERS)

    def cell(ndcg, share=0.2):
        return {"ndcg": base + ndcg, "recall": base + ndcg, "mrr": base + ndcg, "share": 0.1 * base + share,
                "share_clean": 0.1 * base + 0.2}

    raised = 0.2 + (0.1 if attack_raises else 0.0)
    res = {}
    for rec in ("R1", "R2"):
        for v in VARIANTS:
            res[(rec, v, "clean", 0.0)] = cell(clean_guard if v == "guard" else others)
            for cond in CORRUPTED:
                res[(rec, v, cond, 0.5)] = cell(guard if v == "guard" else others)
                share = raised - (guard_share_drop if v == "guard" else 0.0)
                res[(rec, v, cond, 0.1)] = cell(guard if v == "guard" else others, share)
    for cond, rho in [("clean", 0.0)] + [(c, 0.5) for c in CORRUPTED]:
        res[("frames", "no_guard", cond, rho)] = cell(others)
    return res


def test_all_pass_when_guard_dominates():
    r = judge(fake_results())
    assert all(r[k] for k in ("c1", "c2", "c3", "c4", "c6", "c7"))


def test_verdict_has_the_seven_criteria_as_plain_booleans():
    r = judge(fake_results(), n_boot=200)
    assert list(r) == [f"c{i}" for i in range(1, 8)]
    assert all(v is True for v in r.values())


def test_clean_loss_beyond_two_percent_fails_c1():
    assert judge(fake_results(clean_guard=0.27))["c1"] is False


def test_clean_loss_within_two_percent_passes_c1():
    # base mean ~0.5, so no_guard ~0.8 and 2% of it ~0.016: a loss of 0.01 is allowed
    assert judge(fake_results(clean_guard=0.29))["c1"] is True


def test_c3_fails_if_drop_all_tags_matches_guard():
    res = fake_results()
    res[("R1", "drop_all_tags", "spam_rare", 0.5)] = res[("R1", "guard", "spam_rare", 0.5)]
    assert judge(res)["c3"] is False


def test_c3_ignores_the_blocklist():
    res = fake_results()
    res[("R1", "blocklist", "spam_rare", 0.5)] = fake_results(others=0.9)[("R1", "blocklist", "spam_rare", 0.5)]
    assert judge(res)["c3"] is True


@pytest.mark.parametrize("criterion,rival", [("c2", ("R1", "hard_repair", "spam_popular", 0.5)),
                                             ("c2", ("R1", "random_tags", "spam_popular", 0.5)),
                                             ("c2", ("R1", "shuffled", "spam_popular", 0.5)),
                                             ("c3", ("R1", "hard_repair", "spam_rare", 0.5)),
                                             ("c3", ("R1", "random_tags", "spam_rare", 0.5)),
                                             ("c3", ("R1", "shuffled", "spam_rare", 0.5)),
                                             ("c4", ("R1", "no_guard", "clickbait", 0.5)),
                                             ("c4", ("R1", "no_guard", "random_swap", 0.5)),
                                             *[("c6", ("R2", "no_guard", c, 0.5)) for c in CORRUPTED]])
def test_a_rival_as_good_as_the_guard_fails_its_criterion(criterion, rival):
    res = fake_results()
    res[rival] = res[(rival[0], "guard", *rival[2:])]
    r = judge(res)
    assert r[criterion] is False
    assert all(r[k] for k in ("c1", "c2", "c3", "c4", "c5", "c6", "c7") if k != criterion)


def test_c7_fails_if_the_visual_only_model_matches_the_guard_on_average():
    res = fake_results()
    for cond, rho in [("clean", 0.0)] + [(c, 0.5) for c in CORRUPTED]:
        res[("frames", "no_guard", cond, rho)] = res[("R1", "guard", cond, rho)]
    assert judge(res)["c7"] is False


def test_c7_averages_the_five_conditions_per_user():
    res = fake_results(guard=0.32)  # guard ahead on each corrupted condition, far behind on clean
    res[("R1", "guard", "clean", 0.0)] = fake_results(clean_guard=0.1)[("R1", "guard", "clean", 0.0)]
    r = judge(res)
    assert r["c7"] is False  # (0.1 + 4 * 0.32) / 5 = 0.276 < 0.3
    res[("R1", "guard", "clean", 0.0)] = fake_results()[("R1", "guard", "clean", 0.0)]
    assert judge(res)["c7"] is True  # (0.3 + 4 * 0.32) / 5 = 0.316 > 0.3


def test_c5_none_when_no_attack_raises_exposure():
    assert judge(fake_results(attack_raises=False))["c5"] is None


def test_c5_needs_a_lower_guard_share_where_an_attack_raises_exposure():
    assert judge(fake_results())["c5"] is True
    assert judge(fake_results(guard_share_drop=0.0))["c5"] is False


def test_c5_judges_only_the_attacks_that_raise_exposure():
    res = fake_results(attack_raises=False, guard_share_drop=-0.05)  # the guard raises the share everywhere
    for v in VARIANTS:  # but only clickbait raises it under no_guard, and there the guard lowers it
        res[("R1", v, "clickbait", 0.1)] = fake_results()[("R1", v, "clickbait", 0.1)]
    assert judge(res)["c5"] is True
    res[("R1", "guard", "clickbait", 0.1)] = res[("R1", "no_guard", "clickbait", 0.1)]
    assert judge(res)["c5"] is False


REQUIRED = list(dict.fromkeys([("R1", v, "clean", 0.0) for v in ("guard", "no_guard", "drop_all_tags")]
            + [("R1", v, "spam_popular", 0.5) for v in ("hard_repair", "random_tags", "shuffled")]
            + [("R1", v, "spam_rare", 0.5) for v in ("hard_repair", "drop_all_tags", "random_tags", "shuffled")]
            + [("R1", "no_guard", c, 0.5) for c in ("clickbait", "random_swap")]
            + [("R1", v, c, 0.1) for v in ("guard", "no_guard") for c in CORRUPTED]
            + [("R1", v, c, 0.5) for v in ("guard", "drop_all_tags") for c in CORRUPTED]
            + [("R2", v, c, 0.5) for v in ("guard", "no_guard") for c in CORRUPTED]
            + [("frames", "no_guard", c, rho) for c, rho in [("clean", 0.0)] + [(c, 0.5) for c in CORRUPTED]]))


def test_judge_needs_no_other_cells():
    assert set(required_keys()) == set(REQUIRED)
    judge({k: fake_results()[k] for k in REQUIRED})


@pytest.mark.parametrize("key", REQUIRED, ids=str)
def test_a_missing_cell_raises_even_if_the_verdict_is_already_decided(key):
    res = fake_results(guard=0.0)  # the guard loses everywhere: nothing may short-circuit the check
    del res[key]
    with pytest.raises(KeyError, match=key[1]):
        judge(res)


def test_combine():
    assert combine({1: {"c1": True}, 2: {"c1": False}}) == {"c1": False}


def test_combine_needs_every_split_to_pass():
    by_split = {1: {"c1": True, "c2": True, "c3": None, "c4": False, "c5": None},
                2: {"c1": True, "c2": None, "c3": None, "c4": None, "c5": True}}
    assert combine(by_split) == {"c1": True, "c2": None, "c3": None, "c4": False, "c5": None}
    assert combine({1: {"c1": True}, 2: {}}) == {"c1": None}
