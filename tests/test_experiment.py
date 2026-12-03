import copy
import math
import zlib
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard import experiment
from crossmodal_guard.data import eval_examples
from crossmodal_guard.evaluation import rank_metrics
from crossmodal_guard.experiment import RECS, Inputs, evaluate, make_split, train_models
from crossmodal_guard.guard import Guard, GuardParams, TextCache
from crossmodal_guard.recommenders import ContentKNN, GatedFusion
from crossmodal_guard.scenarios import build_scenario
from crossmodal_guard.tags import tag_key
from crossmodal_guard.variants import VARIANTS, HardParams, VariantCtx, apply_variant
from crossmodal_guard.visibility import exposure_share, lift
from tests.fakes import DIM, basis, encode


def test_exposure_share_counts_attacked_in_topk():
    s = torch.tensor([[4., 3., 2., 1.]])
    assert exposure_share(s, torch.tensor([True, False, False, True]), k=2)[0] == 0.5
    assert math.isnan(lift(np.zeros(3), np.zeros(3)))


def test_exposure_share_is_per_user_and_divides_by_the_list_length():
    s = torch.tensor([[1., 2., 3.], [3., 2., 1.]])
    attacked = torch.tensor([True, False, False])
    share = exposure_share(s, attacked, k=1)
    assert isinstance(share, np.ndarray) and share.tolist() == [0.0, 1.0]
    assert exposure_share(s, attacked, k=20).tolist() == pytest.approx([1 / 3, 1 / 3])  # only 3 candidates


def test_lift_is_the_ratio_of_mean_shares():
    assert lift(np.array([0.2, 0.4]), np.array([0.1, 0.2])) == pytest.approx(2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_exposure_share_with_gpu_scores_and_cpu_mask():
    s = torch.tensor([[4., 3., 2., 1.]]).cuda()
    assert exposure_share(s, torch.tensor([True, False, False, True]), k=2)[0] == 0.5


# tiny world: 120 items with a cat/dog/car/food visual, titles that match it, random users
N, SEEDS, NAMES = 120, (0, 1), ("cat", "dog", "car", "food")
IDS = [100 + i for i in range(N)]
CFG = {"cold_frac": 0.4, "modalities": ["text", "cover", "frames"], "dim": 8, "epochs": 1, "lr": 0.01,
       "batch_size": 32}
PARAMS, HARD = GuardParams(20.0, 20.0, "repair", k=3), HardParams(30.0, 3)
ALL_CONDITIONS = ("clean", "spam_popular", "spam_rare", "clickbait", "random_swap", "drop_text", "drop_visual")


def jittered_encode(texts):
    """The fake encoder plus a small fixed offset per string, so that no two titles share an embedding (ties would
    make rankings depend on the sort algorithm)."""
    seeds = [zlib.crc32(t.encode()) for t in texts]
    return encode(texts) + 0.1 * torch.stack([torch.randn(DIM, generator=torch.Generator().manual_seed(s))
                                              for s in seeds])


def tiny_inputs(device="cpu"):
    g = torch.Generator().manual_seed(0)
    names = [NAMES[r % 4] for r in range(N)]
    titles = {r: f"{n} # {n}" + (" # Big Cat" if r % 3 == 0 else "") + f" # t{r:03d}" for r, n in enumerate(names)}
    vis = torch.stack([basis(n) for n in names]) + 0.3 * torch.randn(N, DIM, generator=g)
    cover = vis + 0.1 * torch.randn(N, DIM, generator=g)
    feats = {"text": F.normalize(jittered_encode([titles[r] for r in range(N)]), dim=1),
             "frames": F.normalize(vis, dim=1), "cover": F.normalize(cover, dim=1)}
    rng = np.random.default_rng(0)
    histories = [[int(i) for i in rng.choice(IDS, 10, replace=False)] for _ in range(80)]
    return Inputs({k: v.to(device) for k, v in feats.items()}, IDS, {i: r for r, i in enumerate(IDS)}, titles,
                  {r: r for r in range(N)}, histories, TextCache(jittered_encode))


INPUTS = tiny_inputs()
SPLIT = make_split(INPUTS, CFG, 0)


@cache
def trained():
    return {s: train_models(INPUTS, SPLIT, CFG, s) for s in SEEDS}


def tiny_run(conditions=ALL_CONDITIONS, rhos=(0.5,), variants=VARIANTS, recs=RECS, pool="test", seeds=SEEDS,
             inputs=INPUTS, models=None):
    models = models or {s: trained()[s] for s in seeds}
    return inputs, SPLIT, pool, models, PARAMS, HARD, conditions, rhos, variants, recs, "{}"


def users(pool):
    ex = eval_examples(INPUTS.histories, SPLIT.warm, SPLIT.val if pool == "val" else SPLIT.test)
    rows = (SPLIT.val_rows if pool == "val" else SPLIT.test_rows).tolist()
    col = {r: c for c, r in enumerate(rows)}
    return [h for h, _ in ex], [{col[INPUTS.id2row[i]] for i in t} for _, t in ex]


def test_train_models_trains_each_modality_and_the_fusion_on_warm_items_only():
    models = train_models(INPUTS, SPLIT, CFG, 0)
    assert set(models) == {"fusion", "text", "cover", "frames"}
    assert models["fusion"].modalities == ["text", "cover", "frames"] and models["frames"].modalities == ["frames"]
    cold = torch.cat([SPLIT.val_rows, SPLIT.test_rows])
    other = {k: v.clone() for k, v in INPUTS.feats.items()}
    for v in other.values():
        v[cold] = torch.randn(len(cold), DIM)
    again = train_models(replace(INPUTS, feats=other), SPLIT, CFG, 0)
    for name, model in models.items():  # same seed, cold features changed: identical weights
        assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again[name].state_dict().values()))


def test_evaluate_keys_and_identity_cells():
    res = evaluate(*tiny_run(conditions=("clean", "spam_popular", "drop_visual"), rhos=(0.5,)))
    assert ("R1", "guard", "spam_popular", 0.5) in res and ("frames", "no_guard", "clean", 0.0) in res
    same = lambda v: res[("R1", v, "drop_visual", 0.5)]["ndcg"]
    assert np.array_equal(same("guard"), same("no_guard"))
    c = res[("R2", "no_guard", "clean", 0.0)]
    assert np.array_equal(c["share"], c["share_clean"])


def test_evaluate_emits_exactly_the_requested_cells():
    res = evaluate(*tiny_run(conditions=("clean", "spam_rare", "drop_text"), rhos=(0.1, 0.5)))
    cells = [("clean", 0.0)] + [(c, rho) for c in ("spam_rare", "drop_text") for rho in (0.1, 0.5)]
    expected = {(rec, v, c, rho) for rec in ("R1", "R2") for v in VARIANTS for c, rho in cells}
    expected |= {(rec, "no_guard", c, rho) for rec in ("frames", "text", "cover") for c, rho in cells}
    assert set(res) == expected
    n_users = len(users("test")[0])
    for value in res.values():
        assert set(value) == {"ndcg", "recall", "mrr", "share", "share_clean"}
        assert all(isinstance(a, np.ndarray) and a.shape == (n_users,) for a in value.values())
    for rec in ("R1", "R2"):  # one scenario per cell: every variant is measured on the same attacked items
        for c, rho in cells:
            assert len({res[(rec, v, c, rho)]["share_clean"].tobytes() for v in VARIANTS}) == 1


def test_evaluate_computes_only_the_requested_variants(monkeypatch):
    seen = []
    monkeypatch.setattr(experiment, "apply_variant", lambda name, *a: seen.append(name) or apply_variant(name, *a))
    res = evaluate(*tiny_run(conditions=("clean", "spam_popular"), variants=("guard",)))
    assert set(seen) == {"guard"}
    assert set(res) == {(rec, "guard", c, rho) for rec in ("R1", "R2") for c, rho in (("clean", 0.0),
                                                                                    ("spam_popular", 0.5))}
    seen.clear()
    res = evaluate(*tiny_run(conditions=("spam_popular",), variants=("no_guard",), recs=("R1",)))
    assert set(res) == {("R1", "no_guard", "spam_popular", 0.5)} and set(seen) <= {"no_guard"}


@pytest.mark.parametrize("pool,offset", [("val", 1000), ("test", 0)])
def test_cells_equal_direct_computation_with_the_pool_corruption_seed(pool, offset):
    seed = 1
    model = trained()[seed]
    res = evaluate(*tiny_run(conditions=("spam_popular",), variants=("no_guard", "random_tags"), recs=("R1", "R2"),
                             pool=pool, seeds=(seed,)))
    rows = SPLIT.val_rows if pool == "val" else SPLIT.test_rows
    hist, targets = users(pool)
    scn = build_scenario("spam_popular", 0.5, INPUTS.feats, rows, INPUTS.titles_by_row, SPLIT.pools, SPLIT.prototype,
                         INPUTS.text_cache, seed + offset)
    attacked, ones = scn.attacked[rows], torch.ones(len(rows), dtype=torch.bool)
    guard = Guard.calibrate(PARAMS, INPUTS.feats, SPLIT.warm_rows, INPUTS.titles_by_row, INPUTS.text_cache, "{}")
    ctx = VariantCtx(guard, SPLIT.warm_rows, HARD, frozenset(map(tag_key, SPLIT.pools["popular"])))
    applied = apply_variant("random_tags", scn, rows, ctx, seed + offset)
    r1, r2 = GatedFusion(model["fusion"], INPUTS.feats, INPUTS.id2row), ContentKNN(INPUTS.feats, INPUTS.id2row)
    for rec, variant, scores in (("R1", "no_guard", r1.score(hist, scn.feats, rows, ones)),
                                 ("R2", "random_tags", r2.score(hist, applied.feats, rows, applied.present))):
        m = rank_metrics(scores, targets, (20,))
        clean = (r1 if rec == "R1" else r2).score(hist, INPUTS.feats, rows, ones)
        got = res[(rec, variant, "spam_popular", 0.5)]
        assert np.array_equal(got["ndcg"], m["ndcg@20"]) and np.array_equal(got["recall"], m["recall@20"])
        assert np.array_equal(got["mrr"], m["mrr"])
        assert np.array_equal(got["share"], exposure_share(scores, attacked))
        assert np.array_equal(got["share_clean"], exposure_share(clean, attacked))
    assert res[("R1", "no_guard", "spam_popular", 0.5)]["share_clean"].any()  # the check above is not vacuous


def test_evaluate_averages_per_user_arrays_over_training_seeds():
    args = dict(conditions=("clean", "random_swap"), variants=("no_guard", "shuffled", "hard_repair"))
    both = evaluate(*tiny_run(**args))
    each = [evaluate(*tiny_run(**args, seeds=(s,))) for s in SEEDS]
    assert set(both) == set(each[0])
    for key, value in both.items():
        for metric, arr in value.items():
            assert np.allclose(arr, (each[0][key][metric] + each[1][key][metric]) / 2, atol=1e-12)
    assert not np.array_equal(each[0][("R1", "no_guard", "random_swap", 0.5)]["share"],
                              each[1][("R1", "no_guard", "random_swap", 0.5)]["share"])


def test_hard_repair_old_only_when_given_and_for_r1_r2():
    args = tiny_run(conditions=("spam_popular",), variants=("hard_repair",))
    assert not any(k[1] == "hard_repair_old" for k in evaluate(*args))
    same = evaluate(*args, hard_old=HARD)
    assert {k for k in same if k[1] == "hard_repair_old"} == {(r, "hard_repair_old", "spam_popular", 0.5)
                                                              for r in ("R1", "R2")}
    for rec in ("R1", "R2"):
        assert np.array_equal(same[(rec, "hard_repair_old", "spam_popular", 0.5)]["ndcg"],
                              same[(rec, "hard_repair", "spam_popular", 0.5)]["ndcg"])
    other = evaluate(*args, hard_old=HardParams(90.0, 1))
    assert not np.array_equal(other[("R1", "hard_repair_old", "spam_popular", 0.5)]["ndcg"],
                              other[("R1", "hard_repair", "spam_popular", 0.5)]["ndcg"])


def test_variants_get_a_warm_calibrated_guard_blocklist_keys_and_the_corruption_seed(monkeypatch):
    seen = []
    monkeypatch.setattr(experiment, "apply_variant",
                        lambda name, scn, rows, ctx, seed: seen.append((name, ctx, seed)) or apply_variant(
                            name, scn, rows, ctx, seed))
    evaluate(*tiny_run(conditions=("spam_popular",), variants=("blocklist",), pool="val", seeds=(1,)))
    (name, ctx, seed), = seen
    assert (name, seed, ctx.hard) == ("blocklist", 1001, HARD)
    assert ctx.blocklist == frozenset(map(tag_key, SPLIT.pools["popular"])) and "bigcat" in ctx.blocklist
    assert torch.equal(ctx.warm_rows, SPLIT.warm_rows) and ctx.guard.text_cache is INPUTS.text_cache
    ref = Guard.calibrate(PARAMS, INPUTS.feats, SPLIT.warm_rows, INPUTS.titles_by_row, INPUTS.text_cache, "{}")
    assert (ctx.guard.params, ctx.guard.template) == (PARAMS, "{}")
    assert (ctx.guard.tag_tau, ctx.guard.title_tau) == (ref.tag_tau, ref.title_tau)
    assert torch.equal(ctx.guard.mu, ref.mu) and torch.equal(ctx.guard.pool_text, ref.pool_text)


@pytest.mark.parametrize("field,value,match", [("pool", "train", "pool"), ("recs", ("R1", "R3"), "R3"),
                                               ("variants", ("guard", "gaurd"), "gaurd"),
                                               ("variants", ("hard_repair_old",), "hard_repair_old"),
                                               ("models", {}, "model"),
                                               ("conditions", ("clean", "spam_rar"), "spam_rar"),
                                               ("conditions", ("clean", "clean"), "twice"),
                                               ("rhos", (0.5, 0.0), "rho"), ("rhos", (1.5,), "rho"),
                                               ("rhos", ("0.5",), "rho"), ("rhos", (0.5, 0.5), "twice")])
def test_evaluate_rejects_bad_arguments(field, value, match, monkeypatch):
    monkeypatch.setattr(experiment.Guard, "calibrate", lambda *a, **k: pytest.fail("checked after the work began"))
    args = dict(zip(("inputs", "split", "pool", "models", "params", "hard", "conditions", "rhos", "variants", "recs",
                     "template"), tiny_run()))
    with pytest.raises(ValueError, match=match):
        evaluate(**{**args, field: value})


def test_check_cells_accepts_every_condition_and_rhos_in_the_unit_interval():
    experiment.check_cells(ALL_CONDITIONS, (0.1, 0.5, 1))


@pytest.mark.parametrize("pool,seed,expected", [("test", 0, 0), ("test", 2, 2), ("val", 0, 1000), ("val", 2, 1002)])
def test_corruption_seed_is_the_training_seed_on_test_and_offset_on_val(pool, seed, expected):
    assert experiment.corruption_seed(pool, seed) == expected


def test_corruption_seed_rejects_an_unknown_pool():
    with pytest.raises(ValueError, match="pool"):
        experiment.corruption_seed("train", 0)


def test_the_observer_sees_every_applied_variant_and_changes_nothing():
    seen = []
    args = tiny_run(conditions=("clean", "spam_rare", "drop_text"), variants=("no_guard", "guard"), recs=("R1",),
                    pool="val")
    observed = evaluate(*args, hard_old=HARD, observe=lambda *a: seen.append(a))
    plain = evaluate(*args, hard_old=HARD)
    assert observed.keys() == plain.keys()
    assert all(np.array_equal(observed[k][m], plain[k][m]) for k in plain for m in plain[k])
    cells = (("clean", 0.0), ("spam_rare", 0.5), ("drop_text", 0.5))
    assert [a[:4] for a in seen] == [(s, c, rho, n) for s in SEEDS for c, rho in cells
                                     for n in ("no_guard", "guard", "hard_repair_old")]
    for seed, cond, rho, name, scn, applied, ctx in seen:
        expected = build_scenario(cond, rho, INPUTS.feats, SPLIT.val_rows, INPUTS.titles_by_row, SPLIT.pools,
                                  SPLIT.prototype, INPUTS.text_cache, experiment.corruption_seed("val", seed))
        assert scn.name == cond and torch.equal(scn.attacked, expected.attacked) and scn.titles == expected.titles
        assert ctx.hard == (HARD if name == "hard_repair_old" else tiny_run()[5])
        if name == "guard" and cond != "drop_text":
            assert set(applied.decisions) == set(SPLIT.val_rows.tolist())
        else:
            assert applied.decisions == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_evaluate_with_features_and_models_on_gpu():
    cpu = evaluate(*tiny_run(conditions=("clean", "spam_rare", "drop_visual"), seeds=(0,)))
    gpu_inputs = tiny_inputs("cuda")
    gpu_models = {0: {k: copy.deepcopy(m).cuda() for k, m in trained()[0].items()}}
    gpu = evaluate(*tiny_run(conditions=("clean", "spam_rare", "drop_visual"), inputs=gpu_inputs,
                             models=gpu_models))
    assert set(gpu) == set(cpu)
    for key, value in cpu.items():
        if key[0] in ("frames", "cover") and key[2] == "drop_visual":
            continue  # items without a visual tie for these models, and devices order ties differently
        for metric, arr in value.items():
            assert np.allclose(gpu[key][metric], arr, atol=1e-6), (key, metric)
