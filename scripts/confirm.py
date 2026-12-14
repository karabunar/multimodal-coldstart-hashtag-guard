"""The one-shot confirmation of one version of the guard layer, on cold-test items. Each real run happens once and is
refused when its verdict.json exists.

  python scripts/confirm.py --version 1            splits 1 and 2 -> results/guard/confirm/
      Refuses if guard_frozen.yaml or the code is not committed. --resume reuses what an interrupted attempt saved
      (log why in docs/guard_deviations.md). --dry-run [--out DIR] [--seeds 0 ...] [--epochs N] takes the same path
      on the cold-validation items of split 0.
  python scripts/confirm.py --version 2            splits 3 and 4 -> results/guard_v2/confirm/
      --dry-run --out DIR: split 0 cold-validation, one seed, one epoch.
      --transfer: the earlier one-time check on the cold-test items of tuning splits 5 and 6 (not a confirmation).
  python scripts/confirm.py --version 3            splits 9 and 10 -> results/guard_v3/confirm/
      --dry-run: split 0 cold-validation, one seed.

The code that produced the reported results is at git tag experiments-as-run."""
import argparse
import hashlib
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from tune import load_or_train, log

from crossmodal_guard.config import load_config
from crossmodal_guard.confirm import MIN_COSINE, _models, _plain, _write, check_files, make_plan, run
from crossmodal_guard.comparison import V1, comparison_table, judge_comparison
from crossmodal_guard.criteria import _visibility, combine
from crossmodal_guard.data import train_examples
from crossmodal_guard.evaluation import paired_bootstrap
from crossmodal_guard.experiment import RECS, check_text_cache, evaluate, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams
from crossmodal_guard.soft_guard import SoftGuard, SoftGuardParams
from crossmodal_guard.model import Recommender, train
from crossmodal_guard.scenarios import CORRUPTED
from crossmodal_guard.tuning_pooled import KEYS, select
from crossmodal_guard.variants import VARIANTS, HardParams

CONDITIONS = ("clean", *CORRUPTED)
RHOS = (0.1, 0.5)


def _inputs(cfg):
    return load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")


def _with_frames_model(inputs, split, cfg, models: dict) -> dict:
    """Adds the frames-only reference model of every training seed to `models`."""
    for seed, m in models.items():
        log(f"training frames model, split {split.seed}, seed {seed}")
        torch.manual_seed(seed)
        m["frames"] = Recommender(["frames"], inputs.feats["text"].shape[1], cfg["dim"])
        train(m["frames"], inputs.feats, train_examples(inputs.histories, split.warm), inputs.id2row, cfg, seed)
    return models


# ---- version 1: the procedure is crossmodal_guard/confirm.py

def confirm_v1(a) -> None:
    config = Path(a.config)
    cfg = load_config(config)
    plan = make_plan(cfg, a.dry_run, out=a.out, seeds=a.seeds, epochs=a.epochs)
    verdict = run(cfg, config.parent / "guard_frozen.yaml", plan, resume=a.resume)
    print(json.dumps(verdict["combined"], indent=2))


# ---- version 2

SPLITS_V2 = (3, 4)
FROZEN_V2 = "configs/soft_guard_frozen.yaml"


def _hashes_v2() -> dict:
    files = [*sorted((ROOT / "crossmodal_guard").glob("*.py")), ROOT / "scripts" / "confirm.py",
             ROOT / "scripts" / "tune.py", ROOT / FROZEN_V2, ROOT / "configs" / "guard.yaml"]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def _snapshot_v2(out: Path) -> dict:
    """Copy of the code of the run; a resumed run must be byte-identical to it."""
    now, record = _hashes_v2(), out / "code.json"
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


def confirm_v2(a) -> None:
    if a.dry_run != bool(a.out):
        raise SystemExit("--out goes with --dry-run, and only with it")
    cfg = load_config(Path(a.config))
    out = Path(a.out) if a.dry_run else Path(cfg["paths"]["results"]).parent / "guard_v2" / "confirm"
    splits, pool, seeds = ((0,), "val", [0]) if a.dry_run else (SPLITS_V2, "test", cfg["train_seeds"])
    if a.dry_run:
        cfg = {**cfg, "epochs": 1}
    if (out / "verdict.json").exists():
        raise SystemExit(f"{out / 'verdict.json'} exists: the confirmation has already been run")
    check_files(cfg)
    out.mkdir(parents=True, exist_ok=True)
    code = _snapshot_v2(out)
    frozen = yaml.safe_load((ROOT / FROZEN_V2).read_text())
    v2, v1 = SoftGuardParams(**frozen["guard"]), GuardParams(**frozen["v1"])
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
                           frozen["template"], hard_old=hard_old, guard_cls=SoftGuard)
            log(f"split {s}: evaluating pool {pool!r}, first version")
            first = evaluate(inputs, split, pool, models, v1, hard, CONDITIONS, RHOS, ("guard",), ("R1", "R2"),
                             frozen["template"], guard_cls=Guard)
            res.update({(rec, V1, c, rho): v for (rec, _, c, rho), v in first.items()})
            _write(path, pickle.dumps(res, protocol=5))
        results[s] = pickle.loads(path.read_bytes())

    verdicts = {}
    for s, res in results.items():
        verdicts[s] = judge_comparison(res, cfg["bootstrap_n"])
        _write(out / f"comparison_split{s}.csv", comparison_table(res, cfg["bootstrap_n"]).to_csv(index=False))
    run = {"dry_run": a.dry_run, "pool": pool, "splits": list(splits), "train_seeds": list(seeds),
           "epochs": cfg["epochs"], "frozen": frozen, "code_sha256": code,
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    verdict = _plain({"combined": combine(verdicts), "splits": verdicts, "run": run})
    _write(out / "verdict.json", json.dumps(verdict, indent=2, allow_nan=False))
    log(f"wrote {out / 'verdict.json'}\n{json.dumps({'combined': verdict['combined'], 'splits': verdict['splits']}, indent=1)}")


# ---- version 2, transfer check (not a confirmation)

TRANSFER_SPLITS = (5, 6)
SPAM = ("spam_popular", "spam_rare")


def transfer_v2(a) -> None:
    config = Path(a.config)
    cfg = load_config(config)
    first = Path(cfg["paths"]["results"])
    out = first.parent / "guard_v2"
    target = out / "transfer" / "transfer.csv"
    if target.exists():
        raise SystemExit(f"{target} exists: the check has been run")
    frozen = yaml.safe_load((config.parent / "guard_frozen.yaml").read_text())
    chosen, feasible = select(pd.read_csv(out / "tune" / "summary.csv"))
    assert feasible
    v2 = SoftGuardParams(fallback="repair", k=10, **{k: (int if k == "min_tags" else float)(chosen[k]) for k in KEYS})
    v1, hard = GuardParams(**frozen["guard"]), HardParams(**frozen["hard"])
    log(f"v2: {v2}")

    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in TRANSFER_SPLITS:
        split = make_split(inputs, cfg, seed)
        models = load_or_train(inputs, split, cfg, out / "models", first / "models")
        models = _with_frames_model(inputs, split, cfg, models)
        results = {}  # (variant, spam_k) -> res
        for k in (5, 1, 2):
            conditions = ("clean", *CORRUPTED) if k == 5 else SPAM
            runs = [("v2", "guard", v2, SoftGuard, ("R1", "R2")),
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
    for seed in TRANSFER_SPLITS:
        t = table[(table.split == seed) & (table.rec == "R1") & (table.variant == "v2")]
        clean = t[(t.cond == "clean")].iloc[0]
        half = t[t.rho == 0.5]
        verdict[seed] = {
            "T1": bool(clean.lo > -0.02 * clean.no_guard_ndcg),
            "T2": bool((half[(half.spam_k == 5) & half.cond.isin(CORRUPTED)].lo > 0).all()),
            "T3": bool((half[half.spam_k < 5].hi >= 0).all())}
    (target.parent / "verdict.json").write_text(json.dumps(verdict, indent=2))
    log(f"wrote {target}\n{json.dumps(verdict, indent=2)}")


# ---- version 3

SPLITS_V3 = (9, 10)
OTHERS = ("no_guard", "hard_repair", "blocklist", "drop_all_tags")


def judge_strict(res: dict, n_boot: int) -> dict:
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


def confirm_v3(a) -> None:
    config = Path(a.config)
    cfg = load_config(config)
    first = Path(cfg["paths"]["results"])
    out = first.parent / "guard_v3" / ("dry_run" if a.dry_run else "confirm")
    if not a.dry_run and (out / "verdict.json").exists():
        raise SystemExit(f"{out / 'verdict.json'} exists: the confirmation has been run")
    out.mkdir(parents=True, exist_ok=True)
    read = lambda name: yaml.safe_load((config.parent / name).read_text())
    v1_file, v2_file, v3_file = (read(f"{stem}_frozen.yaml") for stem in ("guard", "soft_guard", "strict_guard"))
    runs = (("v3", SoftGuardParams(**v3_file["guard"]), SoftGuard),
            ("v2", SoftGuardParams(**v2_file["guard"]), SoftGuard),
            ("v1", GuardParams(**v1_file["guard"]), Guard))
    hard, template = HardParams(**v1_file["hard"]), v1_file["template"]
    splits, pool, seeds = ((0,), "val", [0]) if a.dry_run else (SPLITS_V3, "test", cfg["train_seeds"])
    cfg = {**cfg, "train_seeds": seeds}
    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")

    rows, verdicts = [], {}
    for s in splits:
        split = make_split(inputs, cfg, s)
        models = load_or_train(inputs, split, cfg, first.parent / "guard_v3" / "models", first / "models")
        models = _with_frames_model(inputs, split, cfg, models)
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
        verdicts[s] = judge_strict({(rec, "guard" if v == "v3" else v, c, r): x for (rec, v, c, r), x in res.items()},
                            cfg["bootstrap_n"])
        log(f"split {s}: {verdicts[s]}")

    if not a.dry_run:
        files = [*sorted((ROOT / "crossmodal_guard").glob("*.py")), Path(__file__).resolve(),
                 *sorted((ROOT / "configs").glob("*guard*.yaml"))]
        record = {"splits": verdicts, "combined": combine(verdicts),
                  "sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
        (out / "verdict.json").write_text(json.dumps(record, indent=2))
        log(f"combined: {record['combined']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--config", default="configs/guard.yaml")
    ap.add_argument("--dry-run", action="store_true", help="split 0 cold-validation items only")
    ap.add_argument("--out", help="dry run of version 1 or 2: the scratch directory")
    ap.add_argument("--seeds", type=int, nargs="+", help="dry run of version 1: training seeds")
    ap.add_argument("--epochs", type=int, help="dry run of version 1: training epochs")
    ap.add_argument("--resume", action="store_true", help="version 1: reuse what an interrupted attempt saved")
    ap.add_argument("--transfer", action="store_true", help="version 2: the transfer check instead")
    a = ap.parse_args(argv)
    # an option a version would ignore must not fall through to a real one-time run
    allowed = {1: {"dry_run", "out", "seeds", "epochs", "resume"}, 2: {"dry_run", "out", "transfer"}, 3: {"dry_run"}}
    given = {k for k in ("dry_run", "out", "seeds", "epochs", "resume", "transfer")
             if getattr(a, k) is not None and getattr(a, k) is not False}
    if given - allowed[a.version]:
        ap.error(f"version {a.version} does not take: {', '.join(sorted(given - allowed[a.version]))}")
    if a.transfer and given - {"transfer"}:
        ap.error("--transfer goes alone")
    if a.transfer:
        transfer_v2(a)
    else:
        {1: confirm_v1, 2: confirm_v2, 3: confirm_v3}[a.version](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
