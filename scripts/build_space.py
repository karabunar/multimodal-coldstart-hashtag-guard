"""Assemble space/ for Hugging Face: only the demo items' covers/titles, features, trained model, app code.
Usage: python scripts/build_space.py [--config configs/default.yaml] [--n-items 200] [--n-users 500]"""
import argparse
import random
import shutil
import sys
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from microlens_robustness.app.demo import save_state
from microlens_robustness.config import load_config
from microlens_robustness.data.features import load_feats
from microlens_robustness.data.loaders import build_index, load_pairs, load_titles
from microlens_robustness.data.split import eval_examples, split_items, train_examples
from microlens_robustness.defense.alignment import adaptive_tau, alignment
from microlens_robustness.models.recommender import Recommender
from microlens_robustness.models.train import train, user_matrix
from microlens_robustness.perturbation.corrupt import make_prototype, popular_tags
from microlens_robustness.data.loaders import load_views

README = """---
title: Cross-modal conflict inspector
sdk: gradio
app_file: app.py
---
Cold-start short-video recommendation under text corruption (MicroLens-50k).
Shows the CLIP text-vs-visual alignment score, the gate weights, and the repair policy.
Data: MicroLens (Westlake University), used for academic research only. Only the items displayed in this demo
are included; the dataset is not offered for download here.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--n-users", type=int, default=500)
    a = ap.parse_args()
    cfg = load_config(a.config)
    raw, out = cfg["paths"]["raw"], ROOT / "space"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    feats, ids = load_feats(cfg["paths"]["cache"])
    feats = {k: v.to(dev) for k, v in feats.items()}
    titles = load_titles(f"{raw}/MicroLens-50k_titles.csv")
    _, id2row = build_index(titles)
    views = load_views(f"{raw}/MicroLens-50k_likes_and_views.txt")
    hist = load_pairs(f"{raw}/MicroLens-50k_pairs.tsv")
    warm, _, test = split_items(ids, cfg["cold_frac"], cfg["seed"])
    warm_rows = torch.tensor(sorted(id2row[i] for i in warm))
    torch.manual_seed(cfg["seed"])
    model = Recommender(cfg["modalities"], feats["text"].shape[1], cfg["dim"]).to(dev)
    train(model, feats, train_examples(hist, warm), id2row, cfg, cfg["seed"])
    tau = adaptive_tau(alignment(feats, warm_rows), cfg["tau_pct"])
    rng = random.Random(cfg["seed"])
    demo_ids = rng.sample(sorted(test), a.n_items)
    users = rng.sample(eval_examples(hist, warm, test), a.n_users)
    u = user_matrix(model, feats, id2row, [h for h, _ in users]).cpu()
    sel = torch.tensor([id2row[i] for i in demo_ids])
    tbr = {id2row[i]: t for i, t in titles.items()}
    state = dict(feats={k: v[sel].cpu() for k, v in feats.items()}, model=model.cpu().eval(), users=u, tau=tau, temp=cfg["temp"],
                 titles={r: titles[i] for r, i in enumerate(demo_ids)},
                 ctx=dict(prototype=make_prototype(feats, warm_rows.tolist(), {id2row[i]: v[1] for i, v in views.items()}).cpu(),
                          tags=popular_tags(tbr, warm_rows.tolist())))
    shutil.rmtree(out, ignore_errors=True)
    (out / "covers").mkdir(parents=True)
    save_state(state, str(out / "state.pt"))
    with zipfile.ZipFile(f"{raw}/MicroLens-50k_covers.zip") as zf:
        for r, i in enumerate(demo_ids):
            (out / "covers" / f"{r}.jpg").write_bytes(zf.read(f"MicroLens-50k_covers/{i}.jpg"))
    shutil.copytree(ROOT / "microlens_robustness", out / "microlens_robustness",
                    ignore=shutil.ignore_patterns("__pycache__", "tests"))
    (out / "app.py").write_text("from microlens_robustness.app.demo import main\n\nmain()\n")
    (out / "README.md").write_text(README)
    (out / "requirements.txt").write_text("torch\ntransformers\nhuggingface-hub<1.0\ngradio<6\nscikit-learn\npandas\npyyaml\nnumpy\npillow\n")


if __name__ == "__main__":
    main()
