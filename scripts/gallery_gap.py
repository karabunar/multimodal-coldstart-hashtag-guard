"""What the demo's smaller gallery costs: cold-validation NDCG@20 of the guard on R1 with repair searching all warm
videos or the 2000-video gallery of the Space. Split 0, pool "val" only; no cold-test item is evaluated.
Usage: python scripts/gallery_gap.py [--config configs/guard.yaml]
Needs guard_frozen.yaml (next to the config) and the models saved by tune.py --version 1. Writes gallery_gap.json."""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.experiment import load_inputs, make_split
from crossmodal_guard.gallery import SPLIT_SEED, load_fusion, measure_gap, sample_gallery
from crossmodal_guard.guard import GuardParams
from crossmodal_guard.variants import HardParams


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    config = Path(ap.parse_args(argv).config)
    cfg = load_config(config)
    frozen = yaml.safe_load((config.parent / "guard_frozen.yaml").read_text())
    results = Path(cfg["paths"]["results"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = load_inputs(cfg, device)
    split = make_split(inputs, cfg, SPLIT_SEED)
    dim = inputs.feats["text"].shape[1]
    models = {s: {"fusion": load_fusion(results / "models", SPLIT_SEED, s, cfg, dim).to(device)}
              for s in cfg["train_seeds"]}
    gap = measure_gap(inputs, split, models, GuardParams(**frozen["guard"]), HardParams(**frozen["hard"]),
                      frozen["template"], sample_gallery(split.warm_rows), cfg["bootstrap_n"])
    path = results / "gallery_gap.json"
    path.write_text(json.dumps(gap, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
