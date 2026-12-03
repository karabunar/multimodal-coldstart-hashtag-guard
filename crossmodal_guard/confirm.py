"""The one-shot confirmation run : the frozen guard on the cold-test items of splits 1 and 2,
judged once by the pre-registered criteria (criteria.judge and criteria.combine, unchanged).

A dry run takes the same path on the cold-validation items of the tuning split only and writes only to a scratch
directory. The Plan cannot describe a dry run that reaches a confirmation split or a test pool.

Order of a run: cheap checks (verdict absent, frozen file committed, code committed, plan, input files), then the
inputs and the text-feature check, then per split: training (models saved), evaluation (raw results saved), then the
latency profile (saved), then the tables and the verdict, read back from the saved files. verdict.json is written last
and atomically, so a failure never leaves one behind; --resume reuses whatever an earlier attempt saved."""
import io
import json
import math
import os
import pickle
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .criteria import (C4_CONDITIONS, C7_RIVALS, CLEAN_TOLERANCE, RHO, RIVALS, VISIBILITY_RHO, _cell, combine, judge,
                       required_keys)
from .data import clip_encoders
from .defense import alignment, visual
from .evaluation import auroc, measure, paired_bootstrap
from .experiment import (GUARDED, RECS, check_cells, check_text_cache, corruption_seed, evaluate, load_inputs,
                         make_split, train_models)
from .guard import Guard, GuardParams, TextCache
from .model import Recommender
from .scenarios import CONDITIONS, CORRUPTED
from .variants import VARIANTS, HardParams
from .visibility import lift, tag_detection, tag_frequency, warm_tag_counts

ROOT = Path(__file__).resolve().parents[1]
CONFIRM_SPLITS = (1, 2)
TRAIN_SEEDS = (0, 1, 2)
RHOS = (RHO, VISIBILITY_RHO)
ALL_VARIANTS = (*VARIANTS, "hard_repair_old")
DECIDING = ("guard", "guard_tags_only", "random_tags", "shuffled")  # the variants that decide per item
ACTIONS = ("keep", "clean", "repair", "visual_only")
SPAM = ("spam_popular", "spam_rare")
METRICS = ("ndcg", "recall", "mrr")
CRITERIA = tuple(f"c{i}" for i in range(1, 8))
VERDICT = "verdict.json"
CODE_PATHS = ("crossmodal_guard", "scripts", "configs")
RAW_FILES = ("MicroLens-50k_titles.csv", "MicroLens-50k_likes_and_views.txt", "MicroLens-50k_pairs.tsv")
CACHE_FILES = ("ids.json", "text.pt", "cover.pt", "frames.pt")
MIN_COSINE = 0.999
PROFILE_ITEMS, PROFILE_SEED, PROFILE_RUNS = 50, 0, 3
CHUNK = 128  # bootstrap columns per matrix product


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# cheap checks

def check_ready(frozen_path: str, out_dir: str) -> None:
    """SystemExit if out_dir/verdict.json exists, or the frozen file is missing, untracked or has uncommitted
    (staged or unstaged) changes."""
    verdict = Path(out_dir) / VERDICT
    if verdict.exists():
        raise SystemExit(f"{verdict} exists: the confirmation has already been run")
    frozen = Path(frozen_path)
    if not frozen.is_file():
        raise SystemExit(f"{frozen} is missing")

    def git(*args):
        return subprocess.run(["git", "-C", str(frozen.parent), *args], capture_output=True, text=True)

    if git("ls-files", "--error-unmatch", "--", frozen.name).returncode:
        raise SystemExit(f"{frozen} is not committed")
    status = git("status", "--porcelain", "--", frozen.name)
    if status.returncode or status.stdout.strip():
        raise SystemExit(f"{frozen} has uncommitted changes: {(status.stdout or status.stderr).strip()}")


def check_code(root, strict: bool) -> dict:
    """{"commit": HEAD, "dirty": porcelain lines} for the code paths of `root`; SystemExit if `strict` and any is
    uncommitted (untracked files included)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    if head.returncode or status.returncode:
        raise SystemExit(f"cannot read the git state of {root}: {(head.stderr + status.stderr).strip()}")
    dirty = status.stdout.splitlines()
    if strict and dirty:
        raise SystemExit("commit the code of the run first; uncommitted: " + ", ".join(line.strip() for line in dirty))
    return {"commit": head.stdout.strip(), "dirty": dirty}


def check_files(cfg) -> None:
    """SystemExit naming every raw data or feature cache file that is missing."""
    paths = ([Path(cfg["paths"]["raw"]) / n for n in RAW_FILES]
             + [Path(cfg["paths"]["cache"]) / n for n in CACHE_FILES])
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit("missing inputs: " + ", ".join(missing))


@dataclass(frozen=True)
class Frozen:
    params: GuardParams
    hard: HardParams
    hard_old: HardParams
    template: str
    raw: dict  # the file's content


def read_frozen(path) -> Frozen:
    raw = yaml.safe_load(Path(path).read_text())
    try:
        return Frozen(GuardParams(**raw["guard"]), HardParams(**raw["hard"]), HardParams(**raw["hard_old"]),
                      str(raw["template"]), raw)
    except (KeyError, TypeError, ValueError) as e:
        raise SystemExit(f"{path} is not a frozen guard configuration: {e!r}") from e


# the plan

def planned_keys(conditions, rhos, variants, recs) -> set[tuple]:
    """The result cells evaluate(..., hard_old=...) returns for these arguments."""
    cells = [(c, rho) for c in conditions for rho in ((0.0,) if c == "clean" else rhos)]
    pairs = [(r, v) for v in variants for r in recs if r in GUARDED or v == "no_guard"]
    pairs += [(r, "hard_repair_old") for r in recs if r in GUARDED]
    return {(r, v, c, rho) for r, v in pairs for c, rho in cells}


@dataclass(frozen=True)
class Plan:
    """What a run computes. Validated on construction, before anything is loaded or trained: a dry run reads pool
    "val" of splits other than the confirmation splits; a real run is exactly the pre-registered one."""
    dry_run: bool
    splits: tuple[int, ...]
    pool: str
    train_seeds: tuple[int, ...]
    epochs: int
    conditions: tuple[str, ...]
    rhos: tuple[float, ...]
    variants: tuple[str, ...]
    recs: tuple[str, ...]
    n_boot: int
    out: Path

    def __post_init__(self):
        for kind, names, known in (("variant", self.variants, VARIANTS), ("recommender", self.recs, RECS)):
            unknown = [n for n in names if n not in known]
            if unknown:
                raise ValueError(f"unknown {kind}: {unknown} (hard_repair_old is always added)")
        check_cells(self.conditions, self.rhos)
        if not self.train_seeds or self.epochs < 1 or self.n_boot < 1:
            raise ValueError("a run needs a training seed, an epoch and a bootstrap sample")
        if self.dry_run:
            if self.pool != "val" or not self.splits or set(self.splits) & set(CONFIRM_SPLITS):
                raise ValueError(f"a dry run reads the validation items of the tuning split only, not pool "
                                 f"{self.pool!r} of splits {self.splits}")
        else:
            expected = {"splits": CONFIRM_SPLITS, "pool": "test", "train_seeds": TRAIN_SEEDS,
                        "conditions": CONDITIONS, "rhos": RHOS, "variants": VARIANTS, "recs": RECS}
            off = {k: getattr(self, k) for k, v in expected.items() if getattr(self, k) != v}
            if off:
                raise ValueError(f"the real run must be the pre-registered one; it differs in {off}")
        missing = set(required_keys()) - planned_keys(self.conditions, self.rhos, self.variants, self.recs)
        if missing:
            raise ValueError(f"the criteria need cells this plan does not compute: {sorted(missing)}")

    def record(self) -> dict:
        """Everything but the output directory, as JSON values."""
        return json.loads(json.dumps({k: v for k, v in asdict(self).items() if k != "out"}))


def _inside(path: Path, directory: Path) -> bool:
    path, directory = path.resolve(), directory.resolve()
    return path == directory or directory in path.parents


def make_plan(cfg, dry_run: bool, out=None, seeds=None, epochs=None) -> Plan:
    """The real run (out = <results>/confirm, everything from the config and the pre-registration) or a dry run on the
    tuning split's cold-validation items, which alone takes `out` (default: a new temporary directory), `seeds` and
    `epochs`."""
    real_out = Path(cfg["paths"]["results"]) / "confirm"
    common = {"conditions": CONDITIONS, "rhos": RHOS, "variants": VARIANTS, "recs": RECS,
              "n_boot": int(cfg["bootstrap_n"])}
    if not dry_run:
        given = [name for name, v in (("--out", out), ("--seeds", seeds), ("--epochs", epochs)) if v is not None]
        if given:
            raise SystemExit(f"{', '.join(given)}: only for a dry run")
        if tuple(cfg["confirm_splits"]) != CONFIRM_SPLITS or tuple(cfg["train_seeds"]) != TRAIN_SEEDS:
            raise SystemExit(f"the config departs from the pre-registered protocol: confirm_splits "
                             f"{cfg['confirm_splits']} (want {list(CONFIRM_SPLITS)}), train_seeds "
                             f"{cfg['train_seeds']} (want {list(TRAIN_SEEDS)})")
        return Plan(False, CONFIRM_SPLITS, "test", TRAIN_SEEDS, int(cfg["epochs"]), out=real_out, **common)
    out = Path(out) if out is not None else Path(tempfile.mkdtemp(prefix="confirm_dry_"))
    if _inside(out, real_out):
        raise SystemExit(f"a dry run never writes to {real_out}: {out}")
    return Plan(True, (int(cfg["tune_split"]),), "val", tuple(int(s) for s in (seeds or cfg["train_seeds"])),
                int(epochs or cfg["epochs"]), out=out, **common)


def _check_reachable(plan: Plan, split_seed: int) -> None:
    """Last line of defence, at every place that reads a split's items."""
    if split_seed not in plan.splits or (plan.dry_run and (split_seed in CONFIRM_SPLITS or plan.pool != "val")):
        raise RuntimeError(f"split {split_seed}, pool {plan.pool!r} is outside this {'dry ' * plan.dry_run}run")


def _pool_rows(plan: Plan, split) -> torch.Tensor:
    _check_reachable(plan, split.seed)
    return split.val_rows if plan.pool == "val" else split.test_rows


# what is collected while evaluate runs

class Collector:
    """An evaluate observer: per-item material for detection.csv and actions.csv, taken from the very scenarios and
    decisions the metrics come from. `data` holds plain numpy arrays:
    - "actions" (seed, cond, rho, variant) -> action index into ACTIONS, tags dropped, attacked; per evaluated row, for
      the deciding variants wherever the guard is on;
    - "items" (seed, cond, rho) -> the guard's -title_score (nan where nothing was scored), -alignment of the full
      title, attacked, has_visual; corrupted conditions only;
    - "tags" (seed, cond, rho) -> -score of each tag (tag_detection), the warm frequency of its key (tag_frequency),
      injected; spam conditions only."""

    def __init__(self, rows: torch.Tensor, warm_counts):
        self.rows, self.warm_counts = rows, warm_counts
        self.data = {"actions": {}, "items": {}, "tags": {}}

    def __call__(self, seed, cond, rho, name, scn, applied, ctx) -> None:
        if name not in DECIDING or not applied.decisions:
            return
        decisions = [applied.decisions[r] for r in self.rows.tolist()]
        attacked = scn.attacked[self.rows].cpu().numpy()
        self.data["actions"][(seed, cond, rho, name)] = {
            "action": np.array([ACTIONS.index(d.action) for d in decisions], dtype=np.int8),
            "dropped": np.array([sum(t.dropped for t in d.tags) for d in decisions], dtype=np.int16),
            "attacked": attacked}
        if name != "guard" or cond not in CORRUPTED:
            return
        vis = visual(scn.feats)
        self.data["items"][(seed, cond, rho)] = {
            "guard_title": np.array([np.nan if d.title_score is None else -d.title_score for d in decisions]),
            "full_title": -alignment(scn.feats, self.rows, ctx.guard.mu).cpu().numpy().astype(float),
            "attacked": attacked, "has_visual": vis[self.rows].any(1).cpu().numpy()}
        if cond in SPAM:
            clip, injected = tag_detection(ctx.guard, scn, self.rows, vis)
            frequency, same = tag_frequency(self.warm_counts, scn, self.rows, vis)
            if not np.array_equal(injected, same):
                raise RuntimeError("the two tag detectors did not score the same tags")
            self.data["tags"][(seed, cond, rho)] = {"clip": clip, "frequency": frequency, "injected": injected}


# latency

def _moved(guard: Guard, device) -> Guard:
    return Guard(guard.params, guard.mu.to(device), guard.tag_tau, guard.title_tau, guard.warm_scores.to(device),
                 guard.pool_visual.to(device), guard.pool_text.to(device), guard.text_cache, guard.template)


def profile_check(guard: Guard, items, encoders: dict, runs: int = PROFILE_RUNS) -> list[dict]:
    """Latency of Guard.check on single items (title, text embedding, visual embedding) with nothing cached: every tag
    and title is encoded again for each item. One row per device of `encoders` ({device: text encoder})."""
    out = []
    for device, encode in encoders.items():
        g = _moved(guard, device)
        moved = [(title, text.to(device), vis.to(device)) for title, text, vis in items]

        def once():
            for title, text, vis in moved:
                g.text_cache = TextCache(encode)
                g.check(title, text, vis)

        m = measure(once, n_warmup=1, n_runs=runs)
        state = sum(t.numel() * t.element_size() for t in (g.mu, g.warm_scores, g.pool_visual, g.pool_text))
        out.append({"device": device, "items": len(moved), "runs": runs, "ms_per_item": m["ms"] / len(moved),
                    "process_gpu_peak_mb": m["gpu_mb"], "process_rss_mb": m["rss_mb"],
                    "torch_threads": torch.get_num_threads(), "guard_state_mb": state / 2**20})
    return out


# reporting

def _counts(n_users: int, n: int, seed: int = 0) -> np.ndarray:
    """[n, n_users] how often each user is drawn in each resample, from the draws of evaluation.bootstrap_ci."""
    idx = np.random.default_rng(seed).integers(0, n_users, size=(n, n_users))
    return np.stack([np.bincount(row, minlength=n_users) for row in idx]).astype(float)


def _ci(counts: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, hi = [], []
    for start in range(0, cols.shape[1], CHUNK):
        means = counts @ cols[:, start:start + CHUNK] / cols.shape[0]
        lo.append(np.percentile(means, 2.5, axis=0))
        hi.append(np.percentile(means, 97.5, axis=0))
    return cols.mean(0), np.concatenate(lo), np.concatenate(hi)


def boot_ci(cols: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """evaluation.bootstrap_ci for each column of `cols` [users, m] at once: (mean, lo, hi), each [m]."""
    return _ci(_counts(cols.shape[0], n, seed), cols)


def _key_order(key) -> tuple:
    rec, variant, cond, rho = key
    return RECS.index(rec), ALL_VARIANTS.index(variant), CONDITIONS.index(cond), rho


def _intervals(res: dict, columns: dict, n_boot: int) -> dict:
    """{name: (mean, lo, hi)} for each per-user array of `columns` {name: array}, on one shared set of resamples."""
    if not columns:
        return {}
    names = list(columns)
    n_users = len(next(iter(res.values()))["ndcg"])
    mean, lo, hi = _ci(_counts(n_users, n_boot), np.stack([columns[n] for n in names], 1))
    return {n: (mean[i], lo[i], hi[i]) for i, n in enumerate(names)}


def metrics_table(res_by_split: dict, n_boot: int) -> pd.DataFrame:
    """One row per split and cell: NDCG@20, Recall@20 and MRR with bootstrap 95% intervals over users, and the paired
    NDCG difference to no_guard of the same recommender, condition and rho."""
    rows = []
    for split, res in res_by_split.items():
        keys = sorted(res, key=_key_order)
        cols = {(k, m): res[k][m] for k in keys for m in METRICS}
        cols |= {(k, "diff"): res[k]["ndcg"] - res[(k[0], "no_guard", *k[2:])]["ndcg"]
                 for k in keys if k[0] in GUARDED and k[1] != "no_guard"}
        ci = _intervals(res, cols, n_boot)
        for k in keys:
            row = {"split": split, "rec": k[0], "variant": k[1], "cond": k[2], "rho": k[3],
                   "n_users": len(res[k]["ndcg"])}
            for m, name in [(m, m) for m in METRICS] + [("diff", "ndcg_diff")]:
                mean, lo, hi = ci.get((k, m), (np.nan,) * 3)
                row |= {name: mean, f"{name}_lo": lo, f"{name}_hi": hi}
            rows.append(row)
    return pd.DataFrame(rows)


def visibility_table(res_by_split: dict, n_boot: int) -> pd.DataFrame:
    """One row per split and attacked cell: the attacked items' share of the top 20 (with interval), their share in
    the clean no_guard ranking, lift, the paired share - share_clean ("raise") and share - no_guard's share."""
    rows = []
    for split, res in res_by_split.items():
        keys = [k for k in sorted(res, key=_key_order) if k[2] != "clean"]
        cols = {(k, "share"): res[k]["share"] for k in keys}
        cols |= {(k, "raise"): res[k]["share"] - res[k]["share_clean"] for k in keys}
        cols |= {(k, "vs"): res[k]["share"] - res[(k[0], "no_guard", *k[2:])]["share"]
                 for k in keys if k[1] != "no_guard"}
        ci = _intervals(res, cols, n_boot)
        for k in keys:
            row = {"split": split, "rec": k[0], "variant": k[1], "cond": k[2], "rho": k[3]}
            for m, name in (("share", "share"), ("raise", "raise"), ("vs", "vs_no_guard")):
                mean, lo, hi = ci.get((k, m), (np.nan,) * 3)
                row |= {name: mean, f"{name}_lo": lo, f"{name}_hi": hi}
                if m == "share":
                    row |= {"share_clean": float(np.mean(res[k]["share_clean"])),
                            "lift": lift(res[k]["share"], res[k]["share_clean"])}
            rows.append(row)
    return pd.DataFrame(rows)


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    return auroc(scores, labels) if 0 < labels.sum() < len(labels) else float("nan")


def _detector(name: str, arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    """(scores, labels), higher score = more likely injected or attacked."""
    if name in ("clip", "frequency"):
        return arrays[name], arrays["injected"]
    keep = arrays["has_visual"]  # without a visual nothing is judged
    scores, labels = arrays[name][keep], arrays["attacked"][keep]
    if name == "guard_title":  # nothing left to score: the guard falls back, the most suspicious verdict
        finite = scores[np.isfinite(scores)]
        scores = np.where(np.isnan(scores), (finite.max() if len(finite) else 0.0) + 1.0, scores)
    return scores, labels


def _by_cell(store: dict) -> dict:
    """{cell: [(seed, arrays)...] + [("all", pooled arrays)]} from {(seed, *cell): arrays}."""
    groups = defaultdict(list)
    for (seed, *cell), arrays in store.items():
        groups[tuple(cell)].append((seed, arrays))
    out = {}
    for cell, entries in groups.items():
        entries.sort(key=lambda e: e[0])
        pooled = {k: np.concatenate([a[k] for _, a in entries]) for k in entries[0][1]}
        out[cell] = [*entries, ("all", pooled)]
    return out


def detection_table(collected_by_split: dict) -> pd.DataFrame:
    """AUROC of the tag detectors (clip: the guard's tag score; frequency: warm-title count of the tag key, CLIP-free,
    reported only) on the spam conditions, and of the item detectors (guard_title: -title_score after tag cleaning;
    full_title: -alignment of the whole title) on the corrupted conditions; per training seed and pooled ("all")."""
    rows = []
    for split, data in collected_by_split.items():
        for level, detectors, store in (("tag", ("clip", "frequency"), data["tags"]),
                                        ("item", ("guard_title", "full_title"), data["items"])):
            cells = _by_cell(store)
            for cond, rho in sorted(cells, key=lambda c: (CONDITIONS.index(c[0]), c[1])):
                for seed, arrays in cells[(cond, rho)]:
                    for name in detectors:
                        scores, labels = _detector(name, arrays)
                        rows.append({"split": split, "seed": seed, "cond": cond, "rho": rho, "level": level,
                                     "detector": name, "n": len(labels), "n_pos": int(labels.sum()),
                                     "auroc": _auroc(scores, labels)})
    return pd.DataFrame(rows)


def actions_table(collected_by_split: dict) -> pd.DataFrame:
    """Decision counts of each deciding variant per condition: all evaluated items, attacked and not attacked ones;
    per training seed and summed ("all")."""
    rows = []
    for split, data in collected_by_split.items():
        cells = _by_cell(data["actions"])
        order = lambda c: (DECIDING.index(c[2]), CONDITIONS.index(c[0]), c[1])
        for cond, rho, variant in sorted(cells, key=order):
            for seed, a in cells[(cond, rho, variant)]:
                for group, mask in (("all", np.ones_like(a["attacked"])), ("attacked", a["attacked"]),
                                    ("not_attacked", ~a["attacked"])):
                    if group != "all" and not mask.any():
                        continue
                    counts = np.bincount(a["action"][mask], minlength=len(ACTIONS))
                    rows.append({"split": split, "seed": seed, "variant": variant, "cond": cond, "rho": rho,
                                 "group": group, "n": int(mask.sum()), **dict(zip(ACTIONS, counts.tolist())),
                                 "tags_dropped": int(a["dropped"][mask].sum())})
    return pd.DataFrame(rows)


def criterion_details(res: dict, n_boot: int) -> dict[str, list[dict]]:
    """The comparisons behind each criterion of criteria.judge, with the mean per-user difference and its paired
    bootstrap interval. Entries with "counts" False are reported only: blocklist (c3), hard_repair_old (c2, c3) and
    c5's check that an attack raises exposure at all."""
    def entry(a_name, b_name, a, b, cond, rho, metric="ndcg", threshold=0.0, counts=True):
        mean, lo, hi = paired_bootstrap(a, b, n_boot)
        return {"comparison": f"{a_name} - {b_name}", "cond": cond, "rho": rho, "metric": metric, "mean_diff": mean,
                "lo": lo, "hi": hi, "threshold": threshold, "passes": bool(lo > threshold), "counts": counts}

    cell = lambda rec, v, cond, rho=RHO: res[_cell(rec, v, cond, rho)]
    ndcg = lambda *a: cell(*a)["ndcg"]
    base = ndcg("R1", "no_guard", "clean")
    out = {"c1": [entry("R1 guard", "R1 no_guard", ndcg("R1", "guard", "clean"), base, "clean", 0.0,
                        threshold=-CLEAN_TOLERANCE * float(np.mean(base)))]}
    for name, (cond, rivals) in RIVALS.items():
        reported = ["blocklist"] * (name == "c3") + ["hard_repair_old"]
        out[name] = [entry("R1 guard", f"R1 {v}", ndcg("R1", "guard", cond), ndcg("R1", v, cond), cond, RHO,
                           counts=v in rivals)
                     for v in (*rivals, *reported) if v in rivals or _cell("R1", v, cond) in res]
    out["c4"] = [entry("R1 guard", "R1 no_guard", ndcg("R1", "guard", c), ndcg("R1", "no_guard", c), c, RHO)
                 for c in C4_CONDITIONS]
    out["c5"] = []
    for cond in CORRUPTED:
        no_guard, guard = cell("R1", "no_guard", cond, VISIBILITY_RHO), cell("R1", "guard", cond, VISIBILITY_RHO)
        raised = entry("R1 no_guard share", "R1 no_guard share_clean", no_guard["share"], no_guard["share_clean"],
                       cond, VISIBILITY_RHO, "share", counts=False)
        out["c5"].append(raised)
        if raised["passes"]:
            out["c5"].append(entry("R1 no_guard share", "R1 guard share", no_guard["share"], guard["share"], cond,
                                   VISIBILITY_RHO, "share"))
    out["c6"] = [entry("R2 guard", "R2 no_guard", ndcg("R2", "guard", c), ndcg("R2", "no_guard", c), c, RHO)
                 for c in CORRUPTED]
    conds = ("clean", *CORRUPTED)
    mean = lambda rec, v: np.mean([ndcg(rec, v, c) for c in conds], axis=0)
    out["c7"] = [entry("R1 guard", f"{rec} {v}", mean("R1", "guard"), mean(rec, v), f"mean({', '.join(conds)})", RHO)
                 for rec, v in C7_RIVALS]
    return out


def details_verdict(details: dict) -> dict[str, bool | None]:
    """The verdict the details imply: every counted comparison passes; None where none is counted (c5)."""
    out = {}
    for name, entries in details.items():
        counted = [e["passes"] for e in entries if e["counts"]]
        out[name] = all(counted) if counted else None
    return out


def combine_splits(verdicts: dict, expected) -> dict:
    """criteria.combine over exactly the `expected` splits; SystemExit if any is missing or extra."""
    if sorted(verdicts) != sorted(expected):
        raise SystemExit(f"verdicts for splits {sorted(verdicts)}, but the run needs splits {sorted(expected)}")
    return combine(verdicts)


def _plain(value):
    """JSON values: numpy scalars to Python, nan and inf to None, tuples to lists, keys to str."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def build_verdict(verdicts: dict, combined: dict, details: dict, run_info: dict) -> dict:
    """The content of verdict.json. "combined" maps c1..c7 to true, false or null (what demo.scope_note reads);
    "splits" and "details" are keyed by split."""
    return _plain({"combined": {k: combined.get(k) for k in CRITERIA},
                   "splits": {s: {k: v.get(k) for k in CRITERIA} for s, v in verdicts.items()},
                   "details": details, "run": run_info})


# the run

def _write(path: Path, data) -> None:
    """Write `data` (str or bytes) atomically: a crash leaves the old file or none, never part of one."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        if isinstance(data, bytes):
            tmp.write_bytes(data)
        else:
            tmp.write_text(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _start_attempt(plan: Plan, frozen: Frozen, code: dict, resume: bool, started: str) -> list[dict]:
    """Refuse to mix with what an earlier attempt computed (saved models, results or profile) unless resuming one of
    the same plan. Returns every attempt so far, this one included; one that computed nothing is only listed."""
    raw, models = plan.out / "raw", plan.out / "models"
    computed = [*models.glob("*.pt"), *raw.glob("split*.pkl"), *raw.glob("profile.json")]
    record = json.loads(json.dumps({"plan": plan.record(), "frozen": frozen.raw}))
    if computed and not resume:
        raise SystemExit(f"{plan.out} holds {len(computed)} results of an earlier attempt. Pass --resume to reuse them "
                         "(and log why in docs/guard_deviations.md), or move them away.")
    if computed:
        saved = json.loads((raw / "plan.json").read_text()) if (raw / "plan.json").is_file() else None
        if saved != record:
            raise SystemExit(f"cannot resume: the saved plan differs from this one.\nsaved: {saved}\nnow:   {record}")
    raw.mkdir(parents=True, exist_ok=True)
    _write(raw / "plan.json", json.dumps(record, indent=2))
    attempts = json.loads((raw / "attempts.json").read_text()) if (raw / "attempts.json").is_file() else []
    attempts.append({"started": started, "commit": code["commit"], "dirty": code["dirty"], "resume": resume})
    _write(raw / "attempts.json", json.dumps(attempts, indent=2))
    return attempts


def _models(inputs, split, cfg, seed: int, directory: Path, log) -> dict:
    """train_models(...), saved to `directory`; models saved by an earlier attempt are loaded instead."""
    names = [*cfg["modalities"], "fusion"]
    paths = {n: directory / f"split{split.seed}_seed{seed}_{n}.pt" for n in names}
    if all(p.is_file() for p in paths.values()):
        log(f"split {split.seed}, seed {seed}: loading the saved models")
        out = {}
        for n, p in paths.items():
            model = Recommender([n] if n != "fusion" else list(cfg["modalities"]), inputs.feats["text"].shape[1],
                                cfg["dim"])
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            out[n] = model.to(inputs.feats["text"].device).eval()
        return out
    log(f"split {split.seed}, seed {seed}: training {names} ({cfg['epochs']} epochs)")
    models = train_models(inputs, split, cfg, seed)
    directory.mkdir(parents=True, exist_ok=True)
    for n, model in models.items():
        buffer = io.BytesIO()
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, buffer)
        _write(paths[n], buffer.getvalue())
    return models


def _evaluate_split(inputs, cfg, plan: Plan, frozen: Frozen, split_seed: int, log) -> dict:
    _check_reachable(plan, split_seed)
    split = make_split(inputs, cfg, split_seed)
    rows = _pool_rows(plan, split)
    timings, models = {"train_s": {}}, {}
    for seed in plan.train_seeds:
        start = time.time()
        models[seed] = _models(inputs, split, {**cfg, "epochs": plan.epochs}, seed, plan.out / "models", log)
        timings["train_s"][seed] = time.time() - start
    collector = Collector(rows, warm_tag_counts(inputs.titles_by_row, split.warm_rows.tolist()))
    log(f"split {split_seed}: evaluating pool {plan.pool!r}, {len(rows)} items")
    start = time.time()
    res = evaluate(inputs, split, plan.pool, models, frozen.params, frozen.hard, plan.conditions, plan.rhos,
                   plan.variants, plan.recs, frozen.template, hard_old=frozen.hard_old, observe=collector)
    timings["evaluate_s"] = time.time() - start
    log(f"split {split_seed}: evaluated in {timings['evaluate_s']:.0f} s")
    return {"split": split_seed, "pool": plan.pool, "res": res, "collected": collector.data,
            "n_users": len(next(iter(res.values()))["ndcg"]), "n_items": len(rows), "timings": timings}


def _profile(inputs, cfg, plan: Plan, frozen: Frozen, cpu_encoder, log) -> dict:
    split_seed = plan.splits[0]
    _check_reachable(plan, split_seed)
    split = make_split(inputs, cfg, split_seed)
    guard = Guard.calibrate(frozen.params, inputs.feats, split.warm_rows, inputs.titles_by_row, inputs.text_cache,
                            frozen.template)
    pool = _pool_rows(plan, split).tolist()
    sample = random.Random(PROFILE_SEED).sample(pool, min(PROFILE_ITEMS, len(pool)))
    vis = visual(inputs.feats)
    items = [(inputs.titles_by_row[r], inputs.feats["text"][r], vis[r]) for r in sample]
    encoders = {"cpu": cpu_encoder()}
    if inputs.feats["text"].device.type == "cuda":
        encoders["cuda"] = inputs.text_cache.encode_fn
    log(f"profiling Guard.check on {len(items)} items of split {split_seed} on {list(encoders)}")
    start = time.time()
    rows = profile_check(guard, items, encoders)
    return {"split": split_seed, "pool": plan.pool, "rows": rows, "seconds": time.time() - start}


def run(cfg, frozen_path, plan: Plan, resume: bool = False, load=None, root=ROOT, cpu_encoder=None, log=_log) -> dict:
    """The whole run (see the module docstring); returns the verdict as written. `load` (no arguments, returns
    experiment.Inputs; default load_inputs on the GPU if there is one), `root` (the git checkout of the code) and
    `cpu_encoder` (no arguments, returns a CPU text encoder for the profile; default CLIP) are for tests."""
    started = _now()
    real_out = Path(cfg["paths"]["results"]) / "confirm"
    if plan.dry_run and _inside(plan.out, real_out):
        raise SystemExit(f"a dry run never writes to {real_out}: {plan.out}")
    check_ready(str(frozen_path), str(plan.out))
    code = check_code(root, strict=not plan.dry_run)
    frozen = read_frozen(frozen_path)
    if load is None:
        check_files(cfg)
        load = lambda: load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    cpu_encoder = cpu_encoder or (lambda: clip_encoders("cpu")[0])
    attempts = _start_attempt(plan, frozen, code, resume, started)
    log(f"{'DRY RUN' if plan.dry_run else 'CONFIRMATION RUN'}: splits {list(plan.splits)}, pool {plan.pool!r}, "
        f"seeds {list(plan.train_seeds)}, {plan.epochs} epochs, out {plan.out}, commit {code['commit'][:10]}"
        + (f", uncommitted {code['dirty']}" if code["dirty"] else ""))

    loaded = []

    def inputs():
        if not loaded:
            log("loading inputs")
            x = load()
            max_abs, min_cos, n = check_text_cache(x)
            log(f"stored vs re-encoded text features, {n} items: max abs diff {max_abs:.3g}, min cosine {min_cos:.6f}")
            if min_cos < MIN_COSINE:
                raise SystemExit(f"BLOCKED: the stored text features do not match the raw titles "
                                 f"(min cosine {min_cos:.6f} < {MIN_COSINE})")
            loaded.append(x)
        return loaded[0]

    raw = plan.out / "raw"
    for split_seed in plan.splits:
        path = raw / f"split{split_seed}.pkl"
        if path.is_file():
            log(f"split {split_seed}: reusing {path}")
            continue
        _write(path, pickle.dumps(_evaluate_split(inputs(), cfg, plan, frozen, split_seed, log), protocol=5))
        log(f"split {split_seed}: saved {path}")
    if not (raw / "profile.json").is_file():
        _write(raw / "profile.json", json.dumps(_profile(inputs(), cfg, plan, frozen, cpu_encoder, log), indent=2))
    return _report(plan, frozen, code, attempts, started, log)


def _report(plan: Plan, frozen: Frozen, code: dict, attempts: list, started: str, log) -> dict:
    """Tables and verdict from the saved raw results only; verdict.json last."""
    start, raw = time.time(), plan.out / "raw"
    saved = {s: pickle.loads((raw / f"split{s}.pkl").read_bytes()) for s in plan.splits}
    planned = planned_keys(plan.conditions, plan.rhos, plan.variants, plan.recs)
    for s, d in saved.items():
        if (d["split"], d["pool"]) != (s, plan.pool) or set(d["res"]) != planned:
            raise SystemExit(f"split {s}: the saved results are not those of this plan (split {d['split']}, pool "
                             f"{d['pool']!r}, missing {sorted(planned - set(d['res']))[:5]}, "
                             f"extra {sorted(set(d['res']) - planned)[:5]})")
    res = {s: d["res"] for s, d in saved.items()}
    log("judging the criteria")
    verdicts = {s: judge(res[s], plan.n_boot) for s in plan.splits}
    if not plan.dry_run and sorted(verdicts) != sorted(CONFIRM_SPLITS):
        raise SystemExit(f"the confirmation needs both splits {CONFIRM_SPLITS}, got {sorted(verdicts)}")
    combined = combine_splits(verdicts, plan.splits)
    details = {s: criterion_details(res[s], plan.n_boot) for s in plan.splits}
    for s in plan.splits:
        if details_verdict(details[s]) != verdicts[s]:
            raise SystemExit(f"split {s}: the reported details disagree with criteria.judge: "
                             f"{details_verdict(details[s])} vs {verdicts[s]}")
    log("writing the tables")
    collected = {s: d["collected"] for s, d in saved.items()}
    profile = json.loads((raw / "profile.json").read_text())
    tables = {"metrics": metrics_table(res, plan.n_boot), "visibility": visibility_table(res, plan.n_boot),
              "detection": detection_table(collected), "actions": actions_table(collected),
              "profile": pd.DataFrame(profile["rows"])}
    for name, table in tables.items():
        _write(plan.out / f"{name}.csv", table.to_csv(index=False))
    run_info = {
        "dry_run": plan.dry_run, "pool": plan.pool, "splits": plan.splits,
        **({"note": "DRY RUN on the cold-validation items of the tuning split: not a confirmation verdict"}
           if plan.dry_run else {}),
        "train_seeds": plan.train_seeds,
        "corruption_seeds": {s: corruption_seed(plan.pool, s) for s in plan.train_seeds},
        "epochs": plan.epochs, "conditions": plan.conditions, "rhos": plan.rhos, "variants": ALL_VARIANTS,
        "recs": plan.recs, "n_boot": plan.n_boot, "frozen": frozen.raw, "code": code, "attempts": attempts,
        "n_users": {s: d["n_users"] for s, d in saved.items()}, "n_items": {s: d["n_items"] for s, d in saved.items()},
        "timings": {"splits": {s: d["timings"] for s, d in saved.items()}, "profile_s": profile["seconds"],
                    "report_s": time.time() - start},
        "deviations": "docs/guard_deviations.md", "started": started, "finished": _now()}
    text = json.dumps(build_verdict(verdicts, combined, details, run_info), indent=2, allow_nan=False)
    _write(plan.out / VERDICT, text)
    log(f"wrote {plan.out / VERDICT}: combined {combined}")
    return json.loads(text)
