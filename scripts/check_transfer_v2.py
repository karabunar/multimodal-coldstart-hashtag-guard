"""One-time transfer check of the chosen second-version setting on the cold-test items of tuning splits 5 and 6
(their cold-validation items were tuned on, so this is not a confirmation). Refuses to run twice.
Usage: python scripts/check_transfer_v2.py [--config configs/guard.yaml]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tune_guard_v2 import fusion_models, log

from crossmodal_guard.config import load_config
from crossmodal_guard.evaluation import paired_bootstrap
from crossmodal_guard.experiment import evaluate, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams
from crossmodal_guard.guard_v2 import GuardV2, GuardV2Params
from crossmodal_guard.model import Recommender, train
from crossmodal_guard.data import train_examples
from crossmodal_guard.scenarios import CORRUPTED
from crossmodal_guard.tuning_v2 import KEYS, select
from crossmodal_guard.variants import HardParams

SPLITS = (5, 6)
SPAM = ("spam_popular", "spam_rare")
RHOS = (0.1, 0.5)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    config = Path(ap.parse_args(argv).config)
    cfg = load_config(config)
    first = Path(cfg["paths"]["results"])
    out = first.parent / "guard_v2"
    target = out / "transfer" / "transfer.csv"
    if target.exists():
        raise SystemExit(f"{target} exists: the check has been run")
    frozen = yaml.safe_load((config.parent / "guard_frozen.yaml").read_text())
    chosen, feasible = select(pd.read_csv(out / "tune" / "summary.csv"))
    assert feasible
    v2 = GuardV2Params(fallback="repair", k=10, **{k: (int if k == "min_tags" else float)(chosen[k]) for k in KEYS})
    v1, hard = GuardParams(**frozen["guard"]), HardParams(**frozen["hard"])
    log(f"v2: {v2}")

    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in SPLITS:
        split = make_split(inputs, cfg, seed)
        models = fusion_models(inputs, split, cfg, out / "models", first / "models")
        for s, m in models.items():
            log(f"training frames model, split {seed}, seed {s}")
            torch.manual_seed(s)
            m["frames"] = Recommender(["frames"], inputs.feats["text"].shape[1], cfg["dim"])
            train(m["frames"], inputs.feats, train_examples(inputs.histories, split.warm), inputs.id2row, cfg, s)
        results = {}  # (variant, spam_k) -> res
        for k in (5, 1, 2):
            conditions = ("clean", *CORRUPTED) if k == 5 else SPAM
            runs = [("v2", "guard", v2, GuardV2, ("R1", "R2")),
                    ("v1", "guard", v1, Guard, ("R1", "R2")),
                    ("others", ("no_guard", "hard_repair", "blocklist", "drop_all_tags"), v1, Guard,
                     ("R1", "R2", "frames"))]
            for name, variants, params, cls, recs in runs:
                log(f"split {seed}, spam_k {k}, {name}")
                variants = (variants,) if isinstance(variants, str) else variants
                res = evaluate(inputs, split, "test", models, params, hard, conditions, RHOS, variants, recs,
                               frozen["template"], guard_cls=cls, spam_k=k)
                for (rec, variant, cond, rho), values in res.items():
                    label = name if variant == "guard" else variant
                    results[(k, rec, label, cond, rho)] = values
        for (k, rec, label, cond, rho), values in results.items():
            base = results[(k, rec if rec != "frames" else "R1", "no_guard", cond, rho)]
            diff, lo, hi = paired_bootstrap(values["ndcg"], base["ndcg"], cfg["bootstrap_n"])
            share, share_lo, share_hi = paired_bootstrap(values["share"], base["share"], cfg["bootstrap_n"])
            rows.append({"split": seed, "spam_k": k, "rec": rec, "variant": label, "cond": cond, "rho": rho,
                         "n_users": len(values["ndcg"]), "ndcg": float(np.mean(values["ndcg"])), "diff": diff,
                         "lo": lo, "hi": hi, "no_guard_ndcg": float(np.mean(base["ndcg"])),
                         "share": float(np.mean(values["share"])), "share_clean": float(np.mean(values["share_clean"])),
                         "share_diff": share, "share_lo": share_lo, "share_hi": share_hi})

    table = pd.DataFrame(rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    verdict = {}
    for seed in SPLITS:
        t = table[(table.split == seed) & (table.rec == "R1") & (table.variant == "v2")]
        clean = t[(t.cond == "clean")].iloc[0]
        half = t[t.rho == 0.5]
        verdict[seed] = {
            "T1": bool(clean.lo > -0.02 * clean.no_guard_ndcg),
            "T2": bool((half[(half.spam_k == 5) & half.cond.isin(CORRUPTED)].lo > 0).all()),
            "T3": bool((half[half.spam_k < 5].hi >= 0).all())}
    (target.parent / "verdict.json").write_text(json.dumps(verdict, indent=2))
    log(f"wrote {target}\n{json.dumps(verdict, indent=2)}")


if __name__ == "__main__":
    main()
