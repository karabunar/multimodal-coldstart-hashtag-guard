"""Run the full grid. Usage: python scripts/run_experiments.py [--config configs/default.yaml]
Writes results/{metrics,auroc,profile}.csv and results/verdict.json."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microlens_robustness.config import load_config
from microlens_robustness.data.features import clip_encoders, load_feats
from microlens_robustness.data.loaders import build_index, load_pairs, load_titles, load_views
from microlens_robustness.data.split import split_items, train_examples
from microlens_robustness.defense.alignment import adaptive_tau, alignment
from microlens_robustness.defense.policy import soft_scale
from microlens_robustness.evaluation.profiling import measure
from microlens_robustness.evaluation.runner import run_grid, verdict
from microlens_robustness.models.recommender import Recommender
from microlens_robustness.models.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    raw, out = cfg["paths"]["raw"], Path(cfg["paths"]["results"])
    out.mkdir(exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    feats, ids = load_feats(cfg["paths"]["cache"])
    feats = {k: v.to(dev) for k, v in feats.items()}
    align_src = "frames" if "frames" in feats else "cover"  # fallback when no frames were extracted
    cfg["modalities"] = [m for m in cfg["modalities"] if m in feats]
    titles = load_titles(f"{raw}/MicroLens-50k_titles.csv")
    assert build_index(titles)[0] == ids, "cache ids do not match titles; re-run extract_features.py"
    _, id2row = build_index(titles)
    views = load_views(f"{raw}/MicroLens-50k_likes_and_views.txt")
    warm, val, test = split_items(ids, cfg["cold_frac"], cfg["seed"])
    enc_text, _ = clip_encoders(dev)
    ctx = dict(id2row=id2row, titles_by_row={id2row[i]: t for i, t in titles.items()},
               views_by_row={id2row[i]: v[1] for i, v in views.items()}, warm=warm, cold_val=val, cold_test=test,
               histories=load_pairs(f"{raw}/MicroLens-50k_pairs.tsv"), encode_text=lambda x: enc_text(x).to(dev))
    df, per_user = run_grid(cfg, feats, ctx)
    df.to_csv(out / "metrics.csv", index=False)
    df[df.auroc.notna()].groupby(["condition", "rho"]).auroc.mean().reset_index().to_csv(out / "auroc.csv", index=False)
    # fusion_hard has no matched controls, so it is reported in metrics.csv but not judged
    json.dump({"fusion_soft": verdict(per_user, cfg, "fusion_soft")}, open(out / "verdict.json", "w"), indent=2, default=float)
    json.dump({"alignment_source": align_src, "modalities": cfg["modalities"], "n_users": int(df.n_users.iloc[0])},
              open(out / "meta.json", "w"))
    # profiling: one fusion model, one item (embed + alignment + policy) and one user query over all cold-test items
    torch.manual_seed(0)
    m = Recommender(cfg["modalities"], feats["text"].shape[1], cfg["dim"]).to(dev)
    train(m, feats, train_examples(ctx["histories"], warm)[:5000], id2row, {**cfg, "epochs": 1}, 0)
    rows = torch.tensor(sorted(id2row[i] for i in test), device=dev)
    tau = adaptive_tau(alignment(feats, torch.tensor(sorted(id2row[i] for i in warm), device=dev)), cfg["tau_pct"])
    u = torch.randn(1, cfg["dim"], device=dev)
    item = lambda: m.item_embed(feats, rows[:1], soft_scale(alignment(feats, rows[:1]), tau))
    query = lambda: m.score(u, m.item_embed(feats, rows)[0])
    prof = {"item_path": measure(item), "query_all_cold": measure(query)}
    cpu = {k: v.cpu() for k, v in feats.items()}
    m.cpu()
    prof["item_path_cpu"] = measure(lambda: m.item_embed(cpu, rows.cpu()[:1], soft_scale(alignment(cpu, rows.cpu()[:1]), tau)))
    pd.DataFrame(prof).T.to_csv(out / "profile.csv")


if __name__ == "__main__":
    main()
