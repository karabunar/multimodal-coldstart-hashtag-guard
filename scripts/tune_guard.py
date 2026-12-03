"""Tune the guard layer and hard_repair on the cold-validation items of the tuning split, then write the frozen
parameters. The cold-test items are never evaluated.
Usage: python scripts/tune_guard.py [--config configs/guard.yaml]
Needs tag_gate.json. Writes the fusion models, both grids and guard_frozen.yaml (next to the config)."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.experiment import load_inputs, make_split
from crossmodal_guard.tuning import (CLEAN_LIMIT, baseline, frozen_config, guard_settings, hard_settings, select,
                                     train_fusion, tune_grid)

HEADER = ("# Written by scripts/tune_guard.py from the cold-validation items of split {split} (R1, mean of training "
          "seeds {seeds}).\n# Frozen before the confirmation splits: do not edit by hand.\n")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def fusion_models(inputs, split, cfg, directory: Path) -> dict:
    """{seed: {"fusion": model}} for evaluate; the state dicts are saved for later tasks."""
    directory.mkdir(parents=True, exist_ok=True)
    models = {}
    for seed in cfg["train_seeds"]:
        log(f"training fusion, split {split.seed}, seed {seed}")
        model = train_fusion(inputs, split, cfg, seed)
        path = directory / f"split{split.seed}_seed{seed}_fusion.pt"
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
        log(f"saved {path}")
        models[seed] = {"fusion": model}
    return models


def report(row: dict) -> None:
    log(", ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                  if k != "no_guard_clean_ndcg"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    config = Path(ap.parse_args(argv).config)
    cfg = load_config(config)
    results = Path(cfg["paths"]["results"])
    gate = json.loads((results / "tag_gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit("BLOCKED: the tag AUROC gate did not pass")
    template = gate["template"]
    out = results / "tune"
    out.mkdir(parents=True, exist_ok=True)

    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    split = make_split(inputs, cfg, cfg["tune_split"])
    models = fusion_models(inputs, split, cfg, results / "models")
    base = baseline(inputs, split, models, template)
    (out / "baseline.json").write_text(json.dumps(base, indent=2))
    log(f"no_guard: {json.dumps(base)}")

    chosen = {}
    for name, variant, settings in (("guard", "guard", guard_settings()), ("hard", "hard_repair", hard_settings())):
        log(f"{name} grid: {len(settings)} settings")
        grid = tune_grid(inputs, split, models, variant, settings, template, base, report)
        grid.to_csv(out / f"{name}_grid.csv", index=False)
        row, feasible = select(grid)
        chosen[name] = row, feasible
        if not feasible:
            log(f"NO FEASIBLE {name} setting (clean loss <= {CLEAN_LIMIT}): taking the smallest clean loss")
        log(f"chosen {name} (feasible={feasible}):\n{row.to_string()}")

    frozen = frozen_config(chosen["guard"][0], chosen["hard"][0], template, chosen["guard"][1], chosen["hard"][1])
    path = config.parent / "guard_frozen.yaml"
    path.write_text(HEADER.format(split=split.seed, seeds=cfg["train_seeds"])
                    + yaml.safe_dump(frozen, sort_keys=False))
    log(f"wrote {path}:\n{path.read_text()}")


if __name__ == "__main__":
    main()
