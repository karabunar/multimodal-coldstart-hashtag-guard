"""One-shot confirmation of guard v3 on the cold-test items of splits 9 and 10
(criteria V1..V5).
  python scripts/confirm_guard_v3.py            the real run, once; refuses if verdict.json exists
  python scripts/confirm_guard_v3.py --dry-run  the same path on split 0 cold-val, one seed; no verdict file"""
import argparse
import hashlib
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
from crossmodal_guard.criteria import _visibility, combine
from crossmodal_guard.data import train_examples
from crossmodal_guard.evaluation import paired_bootstrap
from crossmodal_guard.experiment import evaluate, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams
from crossmodal_guard.guard_v2 import GuardV2, GuardV2Params
from crossmodal_guard.model import Recommender, train
from crossmodal_guard.scenarios import CORRUPTED
from crossmodal_guard.variants import HardParams

SPLITS = (9, 10)
CONDITIONS = ("clean", *CORRUPTED)
RHOS = (0.1, 0.5)
OTHERS = ("no_guard", "hard_repair", "blocklist", "drop_all_tags")


def judge(res: dict, n_boot: int) -> dict:
    """V1..V5; `res` holds guard v3 under the variant name "guard"."""
    def interval(rec, cond):
        key = (rec, "guard", cond, 0.0 if cond == "clean" else 0.5)
        base = res[(rec, "no_guard", cond, key[3])]["ndcg"]
        _, lo, hi = paired_bootstrap(res[key]["ndcg"], base, n_boot)
        return lo, hi, float(np.mean(base))

    out = {}
    for name, rec in (("V1", "R1"), ("V2", "R2")):
        lo, _, base = interval(rec, "clean")
        out[name] = bool(lo > -0.02 * base)
    out["V3"] = all(interval("R1", c)[0] > 0 for c in ("clickbait", "random_swap"))
    out["V4"] = all(interval("R1", c)[1] >= 0 for c in ("spam_popular", "spam_rare"))
    v5 = _visibility(res, lambda a, b: paired_bootstrap(a, b, n_boot)[1] > 0)
    out["V5"] = None if v5 is None else bool(v5)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    config = Path(a.config)
    cfg = load_config(config)
    first = Path(cfg["paths"]["results"])
    out = first.parent / "guard_v3" / ("dry_run" if a.dry_run else "confirm")
    if not a.dry_run and (out / "verdict.json").exists():
        raise SystemExit(f"{out / 'verdict.json'} exists: the confirmation has been run")
    out.mkdir(parents=True, exist_ok=True)
    read = lambda name: yaml.safe_load((config.parent / name).read_text())
    v1_file, v2_file, v3_file = (read(f"guard{s}_frozen.yaml") for s in ("", "_v2", "_v3"))
    runs = (("v3", GuardV2Params(**v3_file["guard"]), GuardV2),
            ("v2", GuardV2Params(**v2_file["guard"]), GuardV2),
            ("v1", GuardParams(**v1_file["guard"]), Guard))
    hard, template = HardParams(**v1_file["hard"]), v1_file["template"]
    splits, pool, seeds = ((0,), "val", [0]) if a.dry_run else (SPLITS, "test", cfg["train_seeds"])
    cfg = {**cfg, "train_seeds": seeds}
    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")

    rows, verdicts = [], {}
    for s in splits:
        split = make_split(inputs, cfg, s)
        models = fusion_models(inputs, split, cfg, first.parent / "guard_v3" / "models", first / "models")
        for seed, m in models.items():
            log(f"training frames model, split {s}, seed {seed}")
            torch.manual_seed(seed)
            m["frames"] = Recommender(["frames"], inputs.feats["text"].shape[1], cfg["dim"])
            train(m["frames"], inputs.feats, train_examples(inputs.histories, split.warm), inputs.id2row, cfg, seed)
        res = {}  # (rec, label, cond, rho) -> per-user metrics
        for label, params, cls in runs:
            log(f"split {s}, {label}")
            got = evaluate(inputs, split, pool, models, params, hard, CONDITIONS, RHOS, ("guard",), ("R1", "R2"),
                           template, guard_cls=cls)
            res.update({(rec, label, c, r): v for (rec, _, c, r), v in got.items()})
        log(f"split {s}, others")
        res.update(evaluate(inputs, split, pool, models, runs[2][1], hard, CONDITIONS, RHOS, OTHERS,
                            ("R1", "R2", "frames"), template))
        for (rec, label, cond, rho), values in res.items():
            base = res[(rec if rec != "frames" else "R1", "no_guard", cond, rho)]
            diff, lo, hi = paired_bootstrap(values["ndcg"], base["ndcg"], cfg["bootstrap_n"])
            rows.append({"split": s, "rec": rec, "variant": label, "cond": cond, "rho": rho,
                         "n_users": len(values["ndcg"]), "ndcg": float(np.mean(values["ndcg"])), "diff": diff,
                         "lo": lo, "hi": hi, "no_guard_ndcg": float(np.mean(base["ndcg"])),
                         "share": float(np.mean(values["share"])), "share_clean": float(np.mean(values["share_clean"]))})
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        verdicts[s] = judge({(rec, "guard" if v == "v3" else v, c, r): x for (rec, v, c, r), x in res.items()},
                            cfg["bootstrap_n"])
        log(f"split {s}: {verdicts[s]}")

    if not a.dry_run:
        files = [*sorted((ROOT / "crossmodal_guard").glob("*.py")), Path(__file__).resolve(),
                 *sorted((ROOT / "configs").glob("guard*.yaml"))]
        record = {"splits": verdicts, "combined": combine(verdicts),
                  "sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
        (out / "verdict.json").write_text(json.dumps(record, indent=2))
        log(f"combined: {record['combined']}")


if __name__ == "__main__":
    main()
