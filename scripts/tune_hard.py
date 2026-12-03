"""Pick tau_pct and k for the hard policy on COLD-VAL only (test is never touched).
Usage: python scripts/tune_hard.py [--config configs/final.yaml]
Rule: among settings whose clean NDCG@20 is within 2% of naive, take the best mean NDCG@20 over the 3 text corruptions."""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.corrupt import make_prototype, popular_tags
from crossmodal_guard.data import clip_encoders, load_feats, build_index, load_pairs, load_titles, load_views, eval_examples, split_items, train_examples
from crossmodal_guard.defense import adaptive_tau, alignment, hub_mean, hard_fallback
from crossmodal_guard.evaluation import rank_metrics, TEXT_CONDS, _rows, apply_condition
from crossmodal_guard.model import Recommender, candidate_scores, train, user_matrix

PCTS, KS, RHO = [10.0, 20.0, 30.0, 40.0], [5, 10, 20], 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.yaml")
    cfg = load_config(ap.parse_args().config)
    raw, dev = cfg["paths"]["raw"], "cuda" if torch.cuda.is_available() else "cpu"
    feats, ids = load_feats(cfg["paths"]["cache"])
    feats = {k: v.to(dev) for k, v in feats.items()}
    titles = load_titles(f"{raw}/MicroLens-50k_titles.csv")
    _, id2row = build_index(titles)
    views = load_views(f"{raw}/MicroLens-50k_likes_and_views.txt")
    warm, val, _ = split_items(ids, cfg["cold_frac"], cfg["seed"])
    warm_rows, val_rows = _rows(warm, id2row), _rows(val, id2row)
    enc_text, _ = clip_encoders(dev)
    tbr = {id2row[i]: t for i, t in titles.items()}
    ctx = dict(titles_by_row=tbr, tags=popular_tags(tbr, warm_rows.tolist()),
               prototype=make_prototype(feats, warm_rows.tolist(), {id2row[i]: v[1] for i, v in views.items()}),
               encode_text=lambda x: enc_text(x).to(dev))
    histories = load_pairs(f"{raw}/MicroLens-50k_pairs.tsv")
    col = {int(r): c for c, r in enumerate(val_rows)}
    ex = eval_examples(histories, warm, val)
    hist, targets = [h for h, _ in ex], [{col[id2row[i]] for i in t} for _, t in ex]
    torch.manual_seed(0)
    model = Recommender(cfg["modalities"], feats["text"].shape[1], cfg["dim"])
    train(model, feats, train_examples(histories, warm), id2row, cfg, 0)
    users = user_matrix(model, feats, id2row, hist)
    mu = hub_mean(feats, warm_rows) if cfg.get("hub_norm") else None
    s_warm = alignment(feats, warm_rows, mu)
    ndcg = lambda f: float(rank_metrics(candidate_scores(model, users, f, val_rows), targets, cfg["ks"])["ndcg@20"].mean())
    conds = {c: apply_condition(c, RHO, feats, val_rows, ctx, 1000) for c in TEXT_CONDS}
    naive = {"clean": ndcg(feats), **{c: ndcg(ft) for c, (ft, _) in conds.items()}}
    rows = []
    for pct in PCTS:
        tau = adaptive_tau(s_warm, pct)
        for k in KS:
            r = dict(tau_pct=pct, k=k, clean=ndcg(hard_fallback(feats, val_rows, alignment(feats, val_rows, mu), tau, warm_rows.tolist(), k)))
            for c, (ft, _) in conds.items():
                r[c] = ndcg(hard_fallback(ft, val_rows, alignment(ft, val_rows, mu), tau, warm_rows.tolist(), k))
            rows.append(r)
    df = pd.DataFrame(rows)
    df["mean_corrupt"] = df[TEXT_CONDS].mean(axis=1)
    out = Path("results/diagnostics/tune")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "hard_grid.csv", index=False)
    print("naive (cold-val):", {k: round(v, 4) for k, v in naive.items()}, "mean_corrupt", round(sum(naive[c] for c in TEXT_CONDS) / 3, 4))
    print(df.round(4).to_string(index=False))
    ok = df[df.clean >= 0.98 * naive["clean"]]
    print("\nwithin 2% clean harm:", "none" if ok.empty else ok.loc[ok.mean_corrupt.idxmax()].round(4).to_dict())


if __name__ == "__main__":
    main()
