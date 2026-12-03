"""One-shot confirmation of the frozen guard on the cold-test items of splits 1 and 2 .

  python scripts/confirm_guard.py [--config configs/guard.yaml]
      The real run, once. Refuses if results/guard/confirm/verdict.json exists, or if guard_frozen.yaml (next to the
      config) or the code is not committed. Writes results/guard/confirm/: metrics.csv, visibility.csv,
      detection.csv, actions.csv, profile.csv, raw/ (results to recompute every table), models/ and, last,
      verdict.json.
  python scripts/confirm_guard.py --resume
      After a crash: reuses the models and raw results an earlier attempt saved (log why in docs/guard_deviations.md).
  python scripts/confirm_guard.py --dry-run [--out DIR] [--seeds 0 ...] [--epochs N]
      The same path on the cold-validation items of the tuning split only (split 0), written to DIR (default: a new
      temporary directory), never to results/guard/confirm. Never reads splits 1 or 2 or any cold-test item."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.confirm import make_plan, run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/guard.yaml")
    ap.add_argument("--dry-run", action="store_true", help="split 0 cold-validation items only, into a scratch dir")
    ap.add_argument("--out", help="dry run only: the scratch directory")
    ap.add_argument("--seeds", type=int, nargs="+", help="dry run only: training seeds")
    ap.add_argument("--epochs", type=int, help="dry run only: training epochs")
    ap.add_argument("--resume", action="store_true", help="reuse what an interrupted attempt saved")
    a = ap.parse_args(argv)
    config = Path(a.config)
    cfg = load_config(config)
    plan = make_plan(cfg, a.dry_run, out=a.out, seeds=a.seeds, epochs=a.epochs)
    verdict = run(cfg, config.parent / "guard_frozen.yaml", plan, resume=a.resume)
    print(json.dumps(verdict["combined"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
