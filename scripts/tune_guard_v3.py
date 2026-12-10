"""Tune guard v3 (the v2 class, stricter rule) on the cold-validation items of several splits. No cold-test item is evaluated and
nothing of the first version is written. Interrupted runs resume from grid.csv.
Usage: python scripts/tune_guard_v3.py [--config configs/guard.yaml]"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.experiment import load_inputs, make_split
from crossmodal_guard.model import Recommender
from crossmodal_guard.tuning import train_fusion
from crossmodal_guard.tuning_v3 import KEYS, SPLITS, measure, row_for, select, settings, summarise


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def fusion_models(inputs, split, cfg, own: Path, frozen: Path) -> dict:
    """Load a saved model (the first version's for split 0, only read), else train and save it under `own`."""
    own.mkdir(parents=True, exist_ok=True)
    models = {}
    for seed in cfg["train_seeds"]:
        name = f"split{split.seed}_seed{seed}_fusion.pt"
        saved = next((d / name for d in (frozen, own) if (d / name).exists()), None)
        if saved:
            model = Recommender(list(cfg["modalities"]), inputs.feats["text"].shape[1], cfg["dim"])
            model.load_state_dict(torch.load(saved))
            model.to(inputs.feats["text"].device).eval()
        else:
            log(f"training fusion, split {split.seed}, seed {seed}")
            model = train_fusion(inputs, split, cfg, seed)
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, own / name)
        models[seed] = {"fusion": model}
    return models


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    cfg = load_config(Path(ap.parse_args(argv).config))
    first = Path(cfg["paths"]["results"])
    template = json.loads((first / "tag_gate.json").read_text())["template"]
    out = first.parent / "guard_v3" / "tune"
    out.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")

    grid_path, ref_path = out / "grid.csv", out / "reference.csv"
    rows = pd.read_csv(grid_path).to_dict("records") if grid_path.exists() else []
    done = {(r["split"], *(r[k] for k in KEYS)) for r in rows}
    refs = []
    for seed in SPLITS:
        split = make_split(inputs, cfg, seed)
        models = fusion_models(inputs, split, cfg, first.parent / "guard_v2" / "models", first / "models")
        grid = settings()
        base = measure(inputs, split, models, "no_guard", grid[0], template)
        for name in ("no_guard", "hard_repair", "blocklist", "drop_all_tags"):
            got = base if name == "no_guard" else measure(inputs, split, models, name, grid[0], template)
            refs.append({"variant": name, **row_for(seed, grid[0], got, base)})
        pd.DataFrame(refs).drop(columns=KEYS).to_csv(ref_path, index=False)
        for i, params in enumerate(grid):
            if (seed, *(getattr(params, k) for k in KEYS)) in done:
                continue
            rows.append(row_for(seed, params, measure(inputs, split, models, "guard", params, template), base))
            pd.DataFrame(rows).to_csv(grid_path, index=False)
            log(f"split {seed} setting {i + 1}/{len(grid)}: R1={rows[-1]['R1_clean_loss']:+.4f} R2={rows[-1]['R2_clean_loss']:+.4f} "
                f"objective={rows[-1]['objective']:.5f}")

    summary = summarise(pd.DataFrame(rows))
    summary.to_csv(out / "summary.csv", index=False)
    row, feasible = select(summary)
    log(f"chosen (feasible={feasible}):\n{row.to_string()}")
    reference = pd.DataFrame(refs).groupby("variant")[["R1_clean_loss", "R2_clean_loss", "objective"]].mean()
    log(f"reference, mean over splits {SPLITS}:\n{reference.to_string()}")


if __name__ == "__main__":
    main()
