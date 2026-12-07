"""Post hoc, descriptive comparisons added after both verdicts; they change no criterion and tune nothing.

1. A vision-only recommender (cover + frames), trained like R1 on splits 1-4, so that the contribution of the text
   modality can be read as fusion minus vision-only.
2. Paired bootstrap of fusion minus each smaller model (clean data).
3. Paired bootstrap of the guard minus its random controls under clickbait and swapped titles (v1 splits).

Reads the saved per-user results of the two confirmation runs and never writes into their folders.
Usage, from the repository root: python scripts/posthoc_vision.py   -> docs/results/posthoc_vision.csv"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.data import eval_examples, train_examples
from crossmodal_guard.evaluation import paired_bootstrap, rank_metrics
from crossmodal_guard.experiment import K, load_inputs, make_split
from crossmodal_guard.model import Recommender, train
from crossmodal_guard.recommenders import GatedFusion

RAW = {1: "results/guard/confirm/raw/split1.pkl", 2: "results/guard/confirm/raw/split2.pkl",
       3: "results/guard_v2/confirm/split3.pkl", 4: "results/guard_v2/confirm/split4.pkl"}
OUT = Path("docs/results/posthoc_vision.csv")
VISION = ["cover", "frames"]


def saved_results(path) -> dict:
    """Per-user results of a confirmation run: the first run wraps them under "res", the second stores them bare."""
    with open(path, "rb") as f:  # our own confirmation output
        data = pickle.load(f)
    return data.get("res", data)


def per_user_ndcg(model, inputs, split, feats):
    examples = eval_examples(inputs.histories, split.warm, split.test)
    col = {r: c for c, r in enumerate(split.test_rows.tolist())}
    targets = [{col[inputs.id2row[i]] for i in t} for _, t in examples]
    present = torch.ones(len(split.test_rows), dtype=torch.bool)
    scores = GatedFusion(model, inputs.feats, inputs.id2row).score(
        [h for h, _ in examples], feats, split.test_rows, present)
    return rank_metrics(scores, targets, (K,))[f"ndcg@{K}"]


def check_pipeline(inputs, cfg, saved):
    """The saved fusion models of split 3 must reproduce the saved per-user NDCG, or nothing here is comparable."""
    split = make_split(inputs, cfg, 3)
    runs = []
    for seed in cfg["train_seeds"]:
        model = Recommender(list(cfg["modalities"]), inputs.feats["text"].shape[1], cfg["dim"])
        state = torch.load(f"results/guard_v2/confirm/models/split3_seed{seed}_fusion.pt", map_location="cpu",
                           weights_only=True)
        model.load_state_dict(state)
        runs.append(per_user_ndcg(model.to(inputs.feats["text"].device), inputs, split, inputs.feats))
    got, want = np.mean(runs, axis=0), saved[("R1", "no_guard", "clean", 0.0)]["ndcg"]
    gap = float(np.abs(got - want).max())
    print(f"pipeline check on split 3: max per-user difference {gap:.2e}", flush=True)
    if gap > 1e-3:
        raise SystemExit("BLOCKED: re-evaluation does not match the saved results")


def row(split, what, cond, rho, a, b, n_boot):
    diff, lo, hi = paired_bootstrap(a, b, n_boot)
    return {"split": split, "comparison": what, "cond": cond, "rho": rho, "n_users": len(a),
            "a": float(np.mean(a)), "b": float(np.mean(b)), "diff": diff, "lo": lo, "hi": hi}


def main() -> None:
    cfg = load_config(Path("configs/guard.yaml"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = load_inputs(cfg, device)
    n_boot = cfg["bootstrap_n"]
    out = []
    for split_seed, path in RAW.items():
        saved = saved_results(path)
        if split_seed == 1:
            check_pipeline(inputs, cfg, saved_results(RAW[3]))
        split = make_split(inputs, cfg, split_seed)
        examples = train_examples(inputs.histories, split.warm)
        runs = []
        for seed in cfg["train_seeds"]:
            torch.manual_seed(seed)
            model = Recommender(VISION, inputs.feats["text"].shape[1], cfg["dim"])
            train(model, inputs.feats, examples, inputs.id2row, cfg, seed)
            runs.append(per_user_ndcg(model, inputs, split, inputs.feats))
            print(f"split {split_seed} seed {seed}: vision-only NDCG@20 {runs[-1].mean():.4f}", flush=True)
        vision = np.mean(runs, axis=0)
        fusion = saved[("R1", "no_guard", "clean", 0.0)]["ndcg"]
        out.append(row(split_seed, "fusion - vision_only", "clean", 0.0, fusion, vision, n_boot))
        for single in ("text", "cover", "frames"):
            out.append(row(split_seed, f"fusion - {single}", "clean", 0.0, fusion,
                           saved[(single, "no_guard", "clean", 0.0)]["ndcg"], n_boot))
        if split_seed in (1, 2):
            for cond in ("clickbait", "random_swap"):
                guard = saved[("R1", "guard", cond, 0.5)]["ndcg"]
                for control in ("random_tags", "shuffled"):
                    out.append(row(split_seed, f"guard - {control}", cond, 0.5, guard,
                                   saved[("R1", control, cond, 0.5)]["ndcg"], n_boot))
        pd.DataFrame(out).to_csv(OUT, index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
