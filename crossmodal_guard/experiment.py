"""Inputs, item splits, training and evaluation of the guard-layer experiments."""
import random
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from .corrupt import make_prototype
from .data import (build_index, clip_encoders, eval_examples, load_feats, load_pairs, load_titles, load_views,
                   split_items, train_examples)
from .evaluation import rank_metrics
from .guard import Guard, GuardParams, TextCache
from .model import Recommender, train
from .recommenders import ContentKNN, GatedFusion
from .scenarios import CONDITIONS, build_scenario, tag_pools
from .tags import tag_key
from .variants import VARIANTS, HardParams, VariantCtx, apply_variant
from .visibility import share_in, top_k

RECS = ("R1", "R2", "frames", "text", "cover")  # R1 gated fusion, R2 content kNN, then single-modality models
GUARDED = ("R1", "R2")  # the single-modality models are evaluated without guard only
POOLS = ("val", "test")
VAL_SEED_OFFSET = 1000
K = 20


@dataclass(frozen=True)
class Inputs:
    feats: dict  # modality -> [n_items, d] on the experiment device
    ids: list[int]
    id2row: dict[int, int]
    titles_by_row: dict[int, str]
    views_by_row: dict[int, int]
    histories: list[list[int]]  # item ids, one list per user
    text_cache: TextCache


@dataclass(frozen=True)
class Split:
    seed: int
    warm: set[int]  # item ids
    val: set[int]
    test: set[int]
    warm_rows: torch.Tensor  # sorted feature rows, on CPU
    val_rows: torch.Tensor
    test_rows: torch.Tensor
    pools: dict[str, list[str]]  # spam tags, from warm titles only
    prototype: torch.Tensor  # clickbait text embedding, from warm items only


def load_inputs(cfg, device) -> Inputs:
    raw = cfg["paths"]["raw"]
    feats, ids = load_feats(cfg["paths"]["cache"])
    titles = load_titles(f"{raw}/MicroLens-50k_titles.csv")
    sorted_ids, id2row = build_index(titles)
    assert sorted_ids == ids, "cache ids do not match titles; re-run extract_features.py"
    views = load_views(f"{raw}/MicroLens-50k_likes_and_views.txt")
    encode_text, _ = clip_encoders(device)
    return Inputs({k: v.to(device) for k, v in feats.items()}, ids, id2row,
                  {id2row[i]: t for i, t in titles.items()}, {id2row[i]: v[1] for i, v in views.items()},
                  load_pairs(f"{raw}/MicroLens-50k_pairs.tsv"), TextCache(lambda x: encode_text(x).to(device)))


def make_split(inputs: Inputs, cfg, seed: int) -> Split:
    warm, val, test = split_items(inputs.ids, cfg["cold_frac"], seed)
    warm_rows, val_rows, test_rows = (torch.tensor(sorted(inputs.id2row[i] for i in s)) for s in (warm, val, test))
    pools = tag_pools(inputs.titles_by_row, warm_rows.tolist())
    assert all(pools.values()), f"empty spam tag pool: { {k: len(v) for k, v in pools.items()} }"
    prototype = make_prototype(inputs.feats, warm_rows.tolist(), inputs.views_by_row)
    return Split(seed, warm, val, test, warm_rows, val_rows, test_rows, pools, prototype)


def check_text_cache(inputs: Inputs, n: int = 200, seed: int = 0) -> tuple[float, float, int]:
    """(max abs difference, min cosine, sample size) between stored text features and a fresh encoding of the
    raw titles of a random sample of items. Blank titles cannot be encoded and are never sampled."""
    rows = [r for r in sorted(inputs.titles_by_row) if inputs.titles_by_row[r].strip()]
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    fresh = inputs.text_cache([inputs.titles_by_row[r] for r in rows])
    stored = inputs.feats["text"][rows].to(fresh)
    return ((fresh - stored).abs().max().item(), F.cosine_similarity(fresh, stored, dim=1).min().item(), len(rows))


def train_models(inputs: Inputs, split: Split, cfg, seed: int) -> dict[str, Recommender]:
    """One model per modality of cfg["modalities"] and the fusion model ("fusion") over all of them, trained as in
    evaluation.run_grid on (history, next item) pairs of warm items only."""
    examples = train_examples(inputs.histories, split.warm)
    models = {}
    for name, mods in [(m, [m]) for m in cfg["modalities"]] + [("fusion", list(cfg["modalities"]))]:
        torch.manual_seed(seed)
        models[name] = Recommender(mods, inputs.feats["text"].shape[1], cfg["dim"])
        train(models[name], inputs.feats, examples, inputs.id2row, cfg, seed)
    return models


def corruption_seed(pool: str, seed: int) -> int:
    """The seed the scenarios of training seed `seed` are corrupted with: the training seed itself on pool "test",
    seed + 1000 on pool "val"."""
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")
    return seed + (VAL_SEED_OFFSET if pool == "val" else 0)


def check_cells(conditions, rhos) -> None:
    """ValueError unless every condition is known and every rho is a number in (0, 1], none given twice."""
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"unknown condition: {unknown} (known: {CONDITIONS})")
    bad = [r for r in rhos if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 < r <= 1]
    if bad:
        raise ValueError(f"every rho must be a number in (0, 1], got {bad}")
    for kind, values in (("condition", conditions), ("rho", rhos)):
        if len(set(values)) < len(values):
            raise ValueError(f"a {kind} is given twice: {list(values)}")


def evaluate(inputs: Inputs, split: Split, pool: str, models: dict[int, dict], params: GuardParams, hard: HardParams,
             conditions, rhos, variants, recs, template: str, hard_old: HardParams | None = None,
             pool_rows=None, observe=None, guard_cls=Guard, spam_k: int = 5) -> dict:
    """Per-user metrics on the cold items of `pool` ("val" or "test"), averaged over the training seeds of `models`
    ({seed: train_models(...)}).

    Keys are (rec, variant, cond, rho); "clean" appears once, with rho 0.0. R1 and R2 get every requested variant,
    the single-modality recommenders only no_guard. With `hard_old`, R1 and R2 also get "hard_repair_old":
    hard_repair with those parameters. Values are per-user arrays: "ndcg", "recall" (both @20), "mrr", "share" (the
    attacked items' part of the top 20) and "share_clean" (the same items' part of the top 20 the recommender gives
    the clean features without guard).

    The guard is calibrated once (by `guard_cls`, which `params` must suit), on the warm items of `split`; the blocklist holds the tag keys of its popular pool.
    With `pool_rows` (warm rows), the guard's repair searches only those; its calibration still uses all warm items.
    Within a training seed one scenario per (cond, rho) serves every variant and recommender. It is corrupted with
    corruption_seed(pool, seed); the variants draw from the same seed.
    `spam_k` is the number of tags a spam condition adds to an item.
    With `observe`, observe(seed, cond, rho, name, scenario, applied, ctx) is called after each variant is applied
    (`name` as reported, `applied` from apply_variant, `ctx` the VariantCtx used); it must not modify its arguments."""
    _check_arguments(pool, models, variants, recs)
    check_cells(conditions, rhos)
    rows = split.val_rows if pool == "val" else split.test_rows
    examples = eval_examples(inputs.histories, split.warm, split.val if pool == "val" else split.test)
    histories = [h for h, _ in examples]
    col = {r: c for c, r in enumerate(rows.tolist())}
    targets = [{col[inputs.id2row[i]] for i in t} for _, t in examples]

    guard = guard_cls.calibrate(params, inputs.feats, split.warm_rows, inputs.titles_by_row, inputs.text_cache, template)
    if pool_rows is not None:
        if not set(torch.as_tensor(pool_rows).tolist()) <= set(split.warm_rows.tolist()):
            raise ValueError("pool_rows must be warm rows of the split")
        guard = guard.with_pool(inputs.feats, pool_rows)
    ctx = VariantCtx(guard, split.warm_rows, hard, frozenset(map(tag_key, split.pools["popular"])))
    runs = [(v, v, ctx, [r for r in recs if r in GUARDED or v == "no_guard"]) for v in variants]
    if hard_old is not None:
        runs.append(("hard_repair_old", "hard_repair", replace(ctx, hard=hard_old), [r for r in recs if r in GUARDED]))
    runs = [run for run in runs if run[3]]  # (name reported, variant applied, context, recommenders)
    active = [r for r in recs if any(r in run[3] for run in runs)]
    cells = [(c, rho) for c in conditions for rho in ((0.0,) if c == "clean" else rhos)]
    all_present = torch.ones(len(rows), dtype=torch.bool)

    per_seed = defaultdict(list)
    for seed in sorted(models):
        corrupt_seed = corruption_seed(pool, seed)
        scorers = {r: _recommender(r, models[seed], inputs) for r in active}
        clean_top = {r: top_k(s.score(histories, inputs.feats, rows, all_present), K) for r, s in scorers.items()}
        for cond, rho in cells:
            scn = build_scenario(cond, rho, inputs.feats, rows, inputs.titles_by_row, split.pools, split.prototype,
                                 inputs.text_cache, corrupt_seed, spam_k)
            attacked = scn.attacked[rows]
            unchanged = {}  # rec -> metrics of the scenario as it is; shared by every variant that leaves it so
            for name, variant, run_ctx, run_recs in runs:
                applied = apply_variant(variant, scn, rows, run_ctx, corrupt_seed)
                if observe is not None:
                    observe(seed, cond, rho, name, scn, applied, run_ctx)
                as_is = applied.feats is scn.feats and bool(applied.present.all())
                for r in run_recs:
                    if as_is and r in unchanged:
                        metrics = unchanged[r]
                    else:
                        scores = scorers[r].score(histories, applied.feats, rows, applied.present)
                        metrics = _metrics(scores, targets, attacked, clean_top[r])
                        if as_is:
                            unchanged[r] = metrics
                    per_seed[(r, name, cond, rho)].append(metrics)
    return {key: {m: np.mean([s[m] for s in seeds], axis=0) for m in seeds[0]} for key, seeds in per_seed.items()}


def _check_arguments(pool, models, variants, recs) -> None:
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")
    if not models:
        raise ValueError("models holds no training seed")
    for kind, names, known in (("recommender", recs, RECS), ("variant", variants, VARIANTS)):
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ValueError(f"unknown {kind}: {unknown} (hard_repair_old is requested through hard_old)")


def _recommender(name: str, models: dict, inputs: Inputs):
    if name == "R2":
        return ContentKNN(inputs.feats, inputs.id2row)
    return GatedFusion(models["fusion" if name == "R1" else name], inputs.feats, inputs.id2row)


def _metrics(scores, targets, attacked, clean_top) -> dict[str, np.ndarray]:
    m = rank_metrics(scores, targets, (K,))
    return {"ndcg": m[f"ndcg@{K}"], "recall": m[f"recall@{K}"], "mrr": m["mrr"],
            "share": share_in(top_k(scores, K), attacked), "share_clean": share_in(clean_top, attacked)}
