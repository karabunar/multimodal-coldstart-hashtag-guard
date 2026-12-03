import os
import time

from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
import psutil
import torch

from crossmodal_guard.corrupt import clickbait, drop_modality, hashtag_spam, make_prototype, popular_tags, random_swap
from crossmodal_guard.data import eval_examples, train_examples
from crossmodal_guard.defense import (adaptive_tau, alignment, hard_fallback, hub_mean, matched_gate_value, mean_repair, random_gate_scale, shuffled_scale, shuffled_scores, soft_scale)
from crossmodal_guard.model import Recommender, candidate_scores, train, user_matrix


def rank_metrics(scores: torch.Tensor, targets: list[set], ks=(10, 20, 50)) -> dict[str, np.ndarray]:
    """Per-user Recall@k, NDCG@k and MRR. `targets` holds candidate column indices."""
    U, C = scores.shape
    rel = torch.zeros(U, C, device=scores.device, dtype=torch.float64)
    for u, t in enumerate(targets):
        rel[u, list(t)] = 1.0
    hit = rel.gather(1, scores.argsort(dim=1, descending=True))
    n_t = rel.sum(1)
    first = (hit.cumsum(1) == 0).sum(1)  # 0-based rank of the first hit; C if none
    out = {"mrr": torch.where(first < C, 1.0 / (first + 1).double(), torch.zeros(U, device=scores.device, dtype=torch.float64))}
    disc = 1.0 / torch.log2(torch.arange(2, C + 2, device=scores.device, dtype=torch.float64))
    for k in ks:
        kk = min(k, C)
        out[f"recall@{k}"] = hit[:, :kk].sum(1) / n_t
        ideal = disc.cumsum(0)[(n_t.clamp(max=kk) - 1).long()]
        out[f"ndcg@{k}"] = (hit[:, :kk] * disc[:kk]).sum(1) / ideal
    return {k: v.cpu().numpy() for k, v in out.items()}


def bootstrap_ci(values, n=1000, seed=0):
    """(mean, lo, hi) with a 95% percentile interval over resampled users."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a, b, n=1000, seed=0):
    """Bootstrap the per-user difference a - b."""
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n, seed)


def auroc(scores, labels) -> float:
    """AUROC of a detector: `labels` 1 = positive, higher `scores` = more positive."""
    return float(roc_auc_score(labels, scores))


def measure(fn, n_warmup=3, n_runs=20) -> dict:
    """Mean latency in ms, peak GPU MB (0 without CUDA), and process RSS in MB."""
    for _ in range(n_warmup):
        fn()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n_runs * 1000
    return {"ms": ms, "gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 2**20}


TEXT_CONDS = ["hashtag_spam", "clickbait", "random_swap"]
CONDITIONS = ["clean"] + TEXT_CONDS + ["drop_text", "drop_visual"]
CONTROLS = ["ctrl_shuffled", "ctrl_constant", "ctrl_random_gate"]
HARD_CONTROLS = ["ctrl_hard_shuffled", "ctrl_hard_mean"]  # same detector with random selection / same selection with a neutral text


def conflict_auroc(s: torch.Tensor, corrupted: torch.Tensor) -> float:
    """Alignment as a detector of injected corruption (low alignment = conflict)."""
    return auroc((-s).cpu().numpy(), corrupted.cpu().numpy().astype(int))


def apply_condition(cond, rho, feats, rows, ctx, seed):
    """Corrupt `rows` (a fraction rho of them). Returns (feats2, mask)."""
    if cond == "clean":
        return feats, torch.zeros(len(feats["text"]), dtype=torch.bool)
    if cond == "hashtag_spam":
        return hashtag_spam(feats, rows, ctx["titles_by_row"], ctx["tags"], ctx["encode_text"], rho, seed)
    if cond == "clickbait":
        return clickbait(feats, rows, ctx["prototype"], rho, seed)
    if cond == "random_swap":
        return random_swap(feats, rows, rho, seed)
    if cond == "drop_text":
        return drop_modality(feats, rows, "text", rho, seed)
    f, m = feats, None  # drop_visual: every visual modality that exists
    for v in [k for k in ("cover", "frames") if k in feats]:
        f, m = drop_modality(f, rows, v, rho, seed)
    return f, m


def _rows(ids, id2row):
    return torch.tensor(sorted(id2row[i] for i in ids))


def _variant_runs(cfg, ft, mask, s_t, s_v, test_rows, warm_rows, on, seed, tau, tau_hard, k_hard, temp):
    """{variant: (model name, features, text-weight multiplier)} for one corrupted condition.
    `on` is False for the drop conditions, where no defense acts (every variant then equals naive fusion)."""
    dev, n, wl = ft["text"].device, len(test_rows), warm_rows.tolist()
    real_v = soft_scale(s_v, tau, temp)  # controls are calibrated on cold-val, never on the test items
    fire_rate = (s_v < tau).float().mean().item()
    soft = {"fusion_naive": None,
            "fusion_soft": soft_scale(s_t, tau, temp),
            "ctrl_shuffled": shuffled_scale(s_t, tau, temp, seed),
            "ctrl_constant": torch.full((n,), real_v.mean().item()),
            "ctrl_random_gate": random_gate_scale(fire_rate, n, matched_gate_value(real_v, fire_rate), seed)}
    runs = {m: (m, ft, None) for m in cfg["modalities"]}
    runs |= {name: ("fusion", ft, sc.to(dev) if on and sc is not None else None)
             for name, sc in soft.items()}
    repair = lambda fn, scores, *a: fn(ft, test_rows, scores, tau_hard, wl, *a) if on else ft
    runs["fusion_hard"] = ("fusion", repair(hard_fallback, s_t, k_hard), None)
    runs["ctrl_hard_shuffled"] = ("fusion", repair(hard_fallback, shuffled_scores(s_t, seed), k_hard), None)
    runs["ctrl_hard_mean"] = ("fusion", repair(mean_repair, s_t), None)
    if cfg.get("oracle"):  # diagnostic upper bound: act on the TRUE corruption mask, not on a detector
        s_or = torch.where(mask[test_rows], 0.0, 1.0)
        runs["oracle_soft"] = ("fusion", ft, s_or.to(dev) if on else None)
        runs["oracle_hard"] = ("fusion", hard_fallback(ft, test_rows, s_or, 0.5, wl) if on else ft, None)
    return runs


def run_grid(cfg, feats, ctx):
    """Train per seed, then evaluate every model x condition x rho on cold-test.
    Returns (DataFrame of mean metrics, {(model, cond, rho): per-user NDCG@20 averaged over seeds})."""
    id2row, ks = ctx["id2row"], cfg["ks"]
    warm_rows, val_rows, test_rows = (_rows(ctx[k], id2row) for k in ("warm", "cold_val", "cold_test"))
    col = {int(r): c for c, r in enumerate(test_rows)}
    ex = eval_examples(ctx["histories"], ctx["warm"], ctx["cold_test"])
    hist = [h for h, _ in ex]
    targets = [{col[id2row[i]] for i in t} for _, t in ex]
    ctx = dict(ctx, tags=popular_tags(ctx["titles_by_row"], warm_rows.tolist()),
               prototype=make_prototype(feats, warm_rows.tolist(), ctx["views_by_row"]))
    temp = cfg["temp"]
    mu = hub_mean(feats, warm_rows) if cfg.get("hub_norm") else None
    s_warm = alignment(feats, warm_rows, mu)
    tau = adaptive_tau(s_warm, cfg["tau_pct"])
    tau_hard, k_hard = adaptive_tau(s_warm, cfg.get("hard_tau_pct", cfg["tau_pct"])), cfg.get("hard_k", 10)
    train_ex = train_examples(ctx["histories"], ctx["warm"])
    rows, acc, key_metric = [], {}, f"ndcg@{ks[1] if len(ks) > 1 else ks[0]}"
    for seed in cfg["train_seeds"]:
        models = {}
        for name, mods in [(m, [m]) for m in cfg["modalities"]] + [("fusion", cfg["modalities"])]:
            torch.manual_seed(seed)
            models[name] = Recommender(mods, feats["text"].shape[1], cfg["dim"])
            train(models[name], feats, train_ex, id2row, cfg, seed)
            print(f"seed {seed}: trained {name}", flush=True)
        users = {n: user_matrix(m, feats, id2row, hist) for n, m in models.items()}
        for cond in CONDITIONS:
            for rho in ([0.0] if cond == "clean" else cfg["rho"]):
                print(f"seed {seed}: {cond} rho={rho}", flush=True)
                ft, mask = apply_condition(cond, rho, feats, test_rows, ctx, seed)
                fv, _ = apply_condition(cond, rho, feats, val_rows, ctx, seed + 1000)
                on = cond not in ("drop_text", "drop_visual")
                s_t, s_v = alignment(ft, test_rows, mu), alignment(fv, val_rows, mu)
                runs = _variant_runs(cfg, ft, mask, s_t, s_v, test_rows, warm_rows, on, seed,
                                     tau, tau_hard, k_hard, temp)
                for name, (mname, f, sc) in runs.items():
                    scores = candidate_scores(models[mname], users[mname], f, test_rows, sc)
                    m = rank_metrics(scores, targets, ks)
                    _, lo, hi = bootstrap_ci(m[key_metric], cfg["bootstrap_n"])
                    rows.append(dict(model=name, condition=cond, rho=rho, seed=seed, n_users=len(targets),
                                     **{f"{key_metric}_lo": lo, f"{key_metric}_hi": hi}, auroc=np.nan
                                     if cond not in TEXT_CONDS or rho >= 1 else conflict_auroc(
                                         s_t, mask[test_rows]), **{k: v.mean() for k, v in m.items()}))
                    acc.setdefault((name, cond, rho), []).append(m[key_metric])
    return pd.DataFrame(rows), {k: np.mean(v, axis=0) for k, v in acc.items()}


def verdict(per_user, cfg, defended="fusion_soft", rho=0.5, metric_tol=0.02):
    """Defended beats each control (paired-bootstrap CI above 0) on >=2 of 3 text corruptions at rho;
    clean NDCG within metric_tol (relative) of the naive fusion."""
    n, res = cfg["bootstrap_n"], {}
    controls = HARD_CONTROLS if defended == "fusion_hard" else CONTROLS
    for cond in TEXT_CONDS:
        diffs = {c: paired_bootstrap(per_user[(defended, cond, rho)], per_user[(c, cond, rho)], n)
                 for c in controls}
        res[cond] = {c: {"diff": d, "lo": lo, "hi": hi, "beats": lo > 0} for c, (d, lo, hi) in diffs.items()}
    wins = sum(all(v["beats"] for v in res[c].values()) for c in TEXT_CONDS)
    clean_d, clean_n = per_user[(defended, "clean", 0.0)].mean(), per_user[("fusion_naive", "clean", 0.0)].mean()
    return {"defended": defended, "rho": rho, "per_corruption": res, "corruptions_won": wins,
            "claim_passes": wins >= 2, "clean_harm_ok": bool((clean_n - clean_d) / clean_n <= metric_tol)}
