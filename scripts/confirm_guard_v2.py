"""One-shot confirmation of the frozen second guard version on the cold-test items of splits 3 and 4.

  python scripts/confirm_guard_v2.py
      The real run, once; refuses if results/guard_v2/confirm/verdict.json exists. Saved models and per-split results
      of an interrupted attempt are reused only if the code and the frozen file are byte-identical.
  python scripts/confirm_guard_v2.py --dry-run --out DIR
      The same path on the cold-validation items of split 0, one training seed, one epoch."""
import argparse
import hashlib
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tune_guard_v2 import log

from crossmodal_guard.config import load_config
from crossmodal_guard.confirm import MIN_COSINE, _models, _plain, _write, check_files
from crossmodal_guard.confirm_v2 import V1, comparison_table, judge_v2
from crossmodal_guard.criteria import combine
from crossmodal_guard.experiment import RECS, check_text_cache, evaluate, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams
from crossmodal_guard.guard_v2 import GuardV2, GuardV2Params
from crossmodal_guard.scenarios import CORRUPTED
from crossmodal_guard.variants import VARIANTS, HardParams

SPLITS = (3, 4)
CONDITIONS = ("clean", *CORRUPTED)
RHOS = (0.1, 0.5)
FROZEN = "configs/guard_v2_frozen.yaml"


def hashes() -> dict:
    files = [*sorted((ROOT / "crossmodal_guard").glob("*.py")), ROOT / "scripts" / "confirm_guard_v2.py",
             ROOT / "scripts" / "tune_guard_v2.py", ROOT / FROZEN, ROOT / "configs" / "guard.yaml"]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def snapshot(out: Path) -> dict:
    """Copy of the code of the run; a resumed run must be byte-identical to it."""
    now, record = hashes(), out / "code.json"
    if record.exists():
        if json.loads(record.read_text()) != now:
            raise SystemExit(f"the code or the frozen file differs from {record}")
        return now
    for name in now:
        target = out / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    _write(record, json.dumps(now, indent=2))
    return now


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", help="dry run only")
    a = ap.parse_args(argv)
    if a.dry_run != bool(a.out):
        raise SystemExit("--out goes with --dry-run, and only with it")
    cfg = load_config(ROOT / "configs" / "guard.yaml")
    out = Path(a.out) if a.dry_run else Path(cfg["paths"]["results"]).parent / "guard_v2" / "confirm"
    splits, pool, seeds = ((0,), "val", [0]) if a.dry_run else (SPLITS, "test", cfg["train_seeds"])
    if a.dry_run:
        cfg = {**cfg, "epochs": 1}
    if (out / "verdict.json").exists():
        raise SystemExit(f"{out / 'verdict.json'} exists: the confirmation has already been run")
    check_files(cfg)
    out.mkdir(parents=True, exist_ok=True)
    code = snapshot(out)
    frozen = yaml.safe_load((ROOT / FROZEN).read_text())
    v2, v1 = GuardV2Params(**frozen["guard"]), GuardParams(**frozen["v1"])
    hard, hard_old = HardParams(**frozen["hard"]), HardParams(**frozen["hard_old"])

    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    _, min_cos, _ = check_text_cache(inputs)
    if min_cos < MIN_COSINE:
        raise SystemExit(f"BLOCKED: stored text features do not match the raw titles (min cosine {min_cos:.6f})")

    results = {}
    for s in splits:
        path = out / f"split{s}.pkl"
        if not path.exists():
            split = make_split(inputs, cfg, s)
            models = {seed: _models(inputs, split, cfg, seed, out / "models", log) for seed in seeds}
            log(f"split {s}: evaluating pool {pool!r}, second version")
            res = evaluate(inputs, split, pool, models, v2, hard, CONDITIONS, RHOS, VARIANTS, RECS,
                           frozen["template"], hard_old=hard_old, guard_cls=GuardV2)
            log(f"split {s}: evaluating pool {pool!r}, first version")
            first = evaluate(inputs, split, pool, models, v1, hard, CONDITIONS, RHOS, ("guard",), ("R1", "R2"),
                             frozen["template"], guard_cls=Guard)
            res.update({(rec, V1, c, rho): v for (rec, _, c, rho), v in first.items()})
            _write(path, pickle.dumps(res, protocol=5))
        results[s] = pickle.loads(path.read_bytes())

    verdicts = {}
    for s, res in results.items():
        verdicts[s] = judge_v2(res, cfg["bootstrap_n"])
        _write(out / f"comparison_split{s}.csv", comparison_table(res, cfg["bootstrap_n"]).to_csv(index=False))
    run = {"dry_run": a.dry_run, "pool": pool, "splits": list(splits), "train_seeds": list(seeds),
           "epochs": cfg["epochs"], "frozen": frozen, "code_sha256": code,
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    verdict = _plain({"combined": combine(verdicts), "splits": verdicts, "run": run})
    _write(out / "verdict.json", json.dumps(verdict, indent=2, allow_nan=False))
    log(f"wrote {out / 'verdict.json'}\n{json.dumps({'combined': verdict['combined'], 'splits': verdict['splits']}, indent=1)}")


if __name__ == "__main__":
    main()
