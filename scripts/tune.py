"""Tune one version of the guard layer on cold-validation items. Cold-test items are never evaluated.
  python scripts/tune.py --version 1|2|3 [--config configs/guard.yaml]
1: tuning split 0; needs tag_gate.json; writes the fusion models, both grids and guard_frozen.yaml next to the config
   (it overwrites them: do not run it again for the reported results).
2: splits 0, 5, 6 (crossmodal_guard/tuning_pooled.py) -> results/guard_v2/tune/; interrupted runs resume from grid.csv.
3: splits 0, 5, 6, 7, 8, stricter rule (crossmodal_guard/tuning_strict.py) -> results/guard_v3/tune/; resumes likewise.
The code that produced the reported results is at git tag experiments-as-run."""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard import tuning, tuning_pooled, tuning_strict
from crossmodal_guard.config import load_config
from crossmodal_guard.experiment import load_inputs, make_split
from crossmodal_guard.model import Recommender

HEADER = ("# Written by scripts/tune.py --version 1 from the cold-validation items of split {split} (R1, mean of "
          "training seeds {seeds}).\n# Frozen before the confirmation splits: do not edit by hand.\n")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def train_and_save(inputs, split, cfg, seed: int, directory: Path):
    log(f"training fusion, split {split.seed}, seed {seed}")
    model = tuning.train_fusion(inputs, split, cfg, seed)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"split{split.seed}_seed{seed}_fusion.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
    log(f"saved {path}")
    return model


def load_or_train(inputs, split, cfg, own: Path, frozen: Path) -> dict:
    """{seed: {"fusion": model}}. A model saved in `frozen` (the first version's, only read) or in `own` is loaded;
    otherwise it is trained and saved under `own`."""
    models = {}
    for seed in cfg["train_seeds"]:
        name = f"split{split.seed}_seed{seed}_fusion.pt"
        saved = next((d / name for d in (frozen, own) if (d / name).exists()), None)
        if saved:
            model = Recommender(list(cfg["modalities"]), inputs.feats["text"].shape[1], cfg["dim"])
            model.load_state_dict(torch.load(saved))
            model.to(inputs.feats["text"].device).eval()
        else:
            model = train_and_save(inputs, split, cfg, seed, own)
        models[seed] = {"fusion": model}
    return models


def _inputs(cfg):
    return load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")


def _report(row: dict) -> None:
    log(", ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                  if k != "no_guard_clean_ndcg"))


def tune_v1(cfg, config: Path) -> None:
    results = Path(cfg["paths"]["results"])
    gate = json.loads((results / "tag_gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit("BLOCKED: the tag AUROC gate did not pass")
    template = gate["template"]
    out = results / "tune"
    out.mkdir(parents=True, exist_ok=True)

    inputs = _inputs(cfg)
    split = make_split(inputs, cfg, cfg["tune_split"])
    models = {seed: {"fusion": train_and_save(inputs, split, cfg, seed, results / "models")}
              for seed in cfg["train_seeds"]}
    base = tuning.baseline(inputs, split, models, template)
    (out / "baseline.json").write_text(json.dumps(base, indent=2))
    log(f"no_guard: {json.dumps(base)}")

    chosen = {}
    for name, variant, settings in (("guard", "guard", tuning.guard_settings()),
                                    ("hard", "hard_repair", tuning.hard_settings())):
        log(f"{name} grid: {len(settings)} settings")
        grid = tuning.tune_grid(inputs, split, models, variant, settings, template, base, _report)
        grid.to_csv(out / f"{name}_grid.csv", index=False)
        row, feasible = tuning.select(grid)
        chosen[name] = row, feasible
        if not feasible:
            log(f"NO FEASIBLE {name} setting (clean loss <= {tuning.CLEAN_LIMIT}): taking the smallest clean loss")
        log(f"chosen {name} (feasible={feasible}):\n{row.to_string()}")

    frozen = tuning.frozen_config(chosen["guard"][0], chosen["hard"][0], template, chosen["guard"][1],
                                  chosen["hard"][1])
    path = config.parent / "guard_frozen.yaml"
    path.write_text(HEADER.format(split=split.seed, seeds=cfg["train_seeds"])
                    + yaml.safe_dump(frozen, sort_keys=False))
    log(f"wrote {path}:\n{path.read_text()}")


def tune_over_splits(cfg, version: int) -> None:
    """Versions 2 and 3: the same loop, with the grid, the splits and the rule of the version's module."""
    rule = {2: tuning_pooled, 3: tuning_strict}[version]
    losses = ["clean_loss"] if version == 2 else ["R1_clean_loss", "R2_clean_loss"]
    first = Path(cfg["paths"]["results"])
    template = json.loads((first / "tag_gate.json").read_text())["template"]
    out = first.parent / f"guard_v{version}" / "tune"
    out.mkdir(parents=True, exist_ok=True)
    inputs = _inputs(cfg)

    keys = rule.KEYS
    grid_path, ref_path = out / "grid.csv", out / "reference.csv"
    rows = pd.read_csv(grid_path).to_dict("records") if grid_path.exists() else []
    done = {(r["split"], *(r[k] for k in keys)) for r in rows}
    refs = []
    for seed in rule.SPLITS:
        split = make_split(inputs, cfg, seed)
        # versions 2 and 3 share the models of the tuning splits they have in common
        models = load_or_train(inputs, split, cfg, first.parent / "guard_v2" / "models", first / "models")
        grid = rule.settings()
        base = rule.measure(inputs, split, models, "no_guard", grid[0], template)
        for name in ("no_guard", "hard_repair", "blocklist", "drop_all_tags"):
            got = base if name == "no_guard" else rule.measure(inputs, split, models, name, grid[0], template)
            refs.append({"variant": name, **rule.row_for(seed, grid[0], got, base)})
        pd.DataFrame(refs).drop(columns=keys).to_csv(ref_path, index=False)
        for i, params in enumerate(grid):
            if (seed, *(getattr(params, k) for k in keys)) in done:
                continue
            measured = rule.measure(inputs, split, models, "guard", params, template)
            rows.append(rule.row_for(seed, params, measured, base))
            pd.DataFrame(rows).to_csv(grid_path, index=False)
            shown = " ".join(f"{k}={rows[-1][k]:+.4f}" for k in losses)
            log(f"split {seed} setting {i + 1}/{len(grid)}: {shown} objective={rows[-1]['objective']:.5f}")

    summary = rule.summarise(pd.DataFrame(rows))
    summary.to_csv(out / "summary.csv", index=False)
    row, feasible = rule.select(summary)
    log(f"chosen (feasible={feasible}):\n{row.to_string()}")
    reference = pd.DataFrame(refs).groupby("variant")[[*losses, "objective"]].mean()
    log(f"reference, mean over splits {rule.SPLITS}:\n{reference.to_string()}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--config", default="configs/guard.yaml")
    a = ap.parse_args(argv)
    config = Path(a.config)
    cfg = load_config(config)
    if a.version == 1:
        tune_v1(cfg, config)
    else:
        tune_over_splits(cfg, a.version)


if __name__ == "__main__":
    main()
