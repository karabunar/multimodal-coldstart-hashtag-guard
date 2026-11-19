import numpy as np
import pandas as pd
import torch

from microlens_robustness.data.split import eval_examples, train_examples
from microlens_robustness.defense.alignment import adaptive_tau, alignment
from microlens_robustness.defense.controls import (calibrate_constant, matched_gate_value, random_gate_scale,
                                                   shuffled_scale)
from microlens_robustness.defense.policy import hard_fallback, soft_scale
from microlens_robustness.evaluation.metrics import auroc, bootstrap_ci, paired_bootstrap, rank_metrics
from microlens_robustness.models.recommender import Recommender
from microlens_robustness.models.train import candidate_scores, train, user_matrix
from microlens_robustness.perturbation.corrupt import (clickbait, drop_modality, hashtag_spam, make_prototype,
                                                       popular_tags, random_swap)

TEXT_CONDS = ["hashtag_spam", "clickbait", "random_swap"]
CONDITIONS = ["clean"] + TEXT_CONDS + ["drop_text", "drop_visual"]
CONTROLS = ["ctrl_shuffled", "ctrl_constant", "ctrl_random_gate"]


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
    tau = adaptive_tau(alignment(feats, warm_rows), cfg["tau_pct"])
    train_ex = train_examples(ctx["histories"], ctx["warm"])
    rows, acc, key_metric = [], {}, f"ndcg@{ks[1] if len(ks) > 1 else ks[0]}"
    for seed in cfg["train_seeds"]:
        models = {}
        for name, mods in [(m, [m]) for m in cfg["modalities"]] + [("fusion", cfg["modalities"])]:
            torch.manual_seed(seed)
            models[name] = Recommender(mods, feats["text"].shape[1], cfg["dim"])
            train(models[name], feats, train_ex, id2row, cfg, seed)
        users = {n: user_matrix(m, feats, id2row, hist) for n, m in models.items()}
        for cond in CONDITIONS:
            for rho in ([0.0] if cond == "clean" else cfg["rho"]):
                ft, mask = apply_condition(cond, rho, feats, test_rows, ctx, seed)
                fv, _ = apply_condition(cond, rho, feats, val_rows, ctx, seed + 1000)
                on = cond not in ("drop_text", "drop_visual")
                s_t, s_v = alignment(ft, test_rows), alignment(fv, val_rows)
                real_v = soft_scale(s_v, tau, temp)
                fired = s_v < tau
                dev = feats["text"].device
                scales = {  # text-weight multipliers per variant (None = untouched)
                    "fusion_naive": None,
                    "fusion_soft": soft_scale(s_t, tau, temp) if on else None,
                    "ctrl_shuffled": shuffled_scale(s_t, tau, temp, seed) if on else None,
                    "ctrl_constant": torch.full((len(test_rows),), calibrate_constant(real_v)) if on else None,
                    "ctrl_random_gate": random_gate_scale(
                        fired.float().mean().item(), len(test_rows),
                        matched_gate_value(real_v, fired.float().mean().item()), seed) if on else None}
                scales = {n: None if sc is None else sc.to(dev) for n, sc in scales.items()}
                runs = {n: (n, ft, None) for n in cfg["modalities"]}
                runs |= {n: ("fusion", ft, sc) for n, sc in scales.items()}
                fh = hard_fallback(ft, test_rows, s_t, tau, warm_rows.tolist()) if on else ft
                runs["fusion_hard"] = ("fusion", fh, None)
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
    for cond in TEXT_CONDS:
        diffs = {c: paired_bootstrap(per_user[(defended, cond, rho)], per_user[(c, cond, rho)], n)
                 for c in CONTROLS}
        res[cond] = {c: {"diff": d, "lo": lo, "hi": hi, "beats": lo > 0} for c, (d, lo, hi) in diffs.items()}
    wins = sum(all(v["beats"] for v in res[c].values()) for c in TEXT_CONDS)
    clean_d, clean_n = per_user[(defended, "clean", 0.0)].mean(), per_user[("fusion_naive", "clean", 0.0)].mean()
    return {"defended": defended, "rho": rho, "per_corruption": res, "corruptions_won": wins,
            "claim_passes": wins >= 2, "clean_harm_ok": bool((clean_n - clean_d) / clean_n <= metric_tol)}
