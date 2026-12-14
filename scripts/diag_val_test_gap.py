"""Diagnostic (not a confirmation): is the clean-data loss of the guard larger on cold-test than on cold-validation
items of the same split, with the same trained models and the same frozen guard? Run after tune.py --version 2 and
confirm.py --version 2 --transfer, so the fusion models of splits 0, 5 and 6 exist. Clean condition only.
Usage: python scripts/diag_val_test_gap.py [--config configs/guard.yaml]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tune import load_or_train, log

from crossmodal_guard.config import load_config
from crossmodal_guard.evaluation import paired_bootstrap
from crossmodal_guard.experiment import evaluate, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams
from crossmodal_guard.soft_guard import SoftGuard, SoftGuardParams
from crossmodal_guard.variants import HardParams

SPLITS = (0, 5, 6)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    config = Path(ap.parse_args(argv).config)
    cfg = load_config(config)
    first = Path(cfg["paths"]["results"])
    out = first.parent / "guard_v2"
    frozen = yaml.safe_load((config.parent / "guard_frozen.yaml").read_text())
    frozen2 = yaml.safe_load((config.parent / "soft_guard_frozen.yaml").read_text())
    v1, v2 = GuardParams(**frozen["guard"]), SoftGuardParams(**frozen2["guard"])
    hard = HardParams(**frozen["hard"])
    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in SPLITS:
        split = make_split(inputs, cfg, seed)
        models = load_or_train(inputs, split, cfg, out / "models", first / "models")
        for pool in ("val", "test"):
            res = {}
            for name, variants, params, cls in (("v1", ("no_guard", "guard", "hard_repair"), v1, Guard),
                                                ("v2", ("guard",), v2, SoftGuard)):
                log(f"split {seed}, pool {pool}, {name}")
                got = evaluate(inputs, split, pool, models, params, hard, ("clean",), (0.5,), variants, ("R1", "R2"),
                               frozen["template"], guard_cls=cls)
                for (rec, variant, cond, rho), values in got.items():
                    res[(rec, name if variant == "guard" else variant)] = values
            for (rec, label), values in res.items():
                if label == "no_guard":
                    continue
                base = res[(rec, "no_guard")]
                diff, lo, hi = paired_bootstrap(values["ndcg"], base["ndcg"], 1000)
                rows.append({"split": seed, "pool": pool, "rec": rec, "variant": label,
                             "no_guard": float(np.mean(base["ndcg"])), "ndcg": float(np.mean(values["ndcg"])),
                             "rel_change": diff / float(np.mean(base["ndcg"])), "lo": lo, "hi": hi})
    table = pd.DataFrame(rows)
    (out / "diag").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "diag" / "val_test_gap.csv", index=False)
    print(table.pivot_table(index=["rec", "variant", "split"], columns="pool", values="rel_change").round(4))


if __name__ == "__main__":
    main()
