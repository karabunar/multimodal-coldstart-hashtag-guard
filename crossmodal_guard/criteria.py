"""The seven pre-registered success criteria, judged on the per-user results of experiment.evaluate.

"Beats" = the lower end of the paired-bootstrap 95% interval of the per-user difference is above 0.
Every criterion reads NDCG@20 at rho 0.5, except c5, which reads the exposure share at rho 0.1."""
import numpy as np

from .evaluation import paired_bootstrap
from .scenarios import CORRUPTED

RHO, VISIBILITY_RHO = 0.5, 0.1
CLEAN_TOLERANCE = 0.02  # c1: relative NDCG loss on clean data the guard may cause
RIVALS = {"c2": ("spam_popular", ("hard_repair", "random_tags", "shuffled")),
          "c3": ("spam_rare", ("hard_repair", "drop_all_tags", "random_tags", "shuffled"))}  # blocklist: reported only
C4_CONDITIONS = ("clickbait", "random_swap")
C7_RIVALS = (("frames", "no_guard"), ("R1", "drop_all_tags"))


def _cell(rec: str, variant: str, cond: str, rho: float = RHO) -> tuple:
    return rec, variant, cond, 0.0 if cond == "clean" else rho


def required_keys() -> list[tuple]:
    """Every result cell judge() reads."""
    keys = [_cell("R1", v, "clean") for v in ("guard", "no_guard")]
    keys += [_cell("R1", v, cond) for cond, rivals in RIVALS.values() for v in ("guard", *rivals)]
    keys += [_cell("R1", v, cond) for cond in C4_CONDITIONS for v in ("guard", "no_guard")]
    keys += [_cell("R1", v, cond, VISIBILITY_RHO) for cond in CORRUPTED for v in ("guard", "no_guard")]
    keys += [_cell("R2", v, cond) for cond in CORRUPTED for v in ("guard", "no_guard")]
    keys += [_cell(rec, v, cond) for rec, v in (("R1", "guard"), *C7_RIVALS) for cond in ("clean", *CORRUPTED)]
    return list(dict.fromkeys(keys))


def judge(res: dict, n_boot: int = 1000) -> dict[str, bool | None]:
    """c1..c7 for one split: True or False, c5 None when no attack raises the exposure of the attacked items.
    Raises KeyError if any cell the criteria need is missing from `res`."""
    missing = [k for k in required_keys() if k not in res]
    if missing:
        raise KeyError(f"results lack {len(missing)} cells the criteria need: {missing}")
    lo = lambda a, b: paired_bootstrap(a, b, n_boot)[1]
    beats = lambda a, b: lo(a, b) > 0
    ndcg = lambda *cell: res[_cell(*cell)]["ndcg"]

    no_guard_clean = ndcg("R1", "no_guard", "clean")
    out = {"c1": lo(ndcg("R1", "guard", "clean"), no_guard_clean) > -CLEAN_TOLERANCE * np.mean(no_guard_clean)}
    for name, (cond, rivals) in RIVALS.items():
        out[name] = all([beats(ndcg("R1", "guard", cond), ndcg("R1", v, cond)) for v in rivals])
    out["c4"] = all([beats(ndcg("R1", "guard", c), ndcg("R1", "no_guard", c)) for c in C4_CONDITIONS])
    out["c5"] = _visibility(res, beats)
    out["c6"] = all([beats(ndcg("R2", "guard", c), ndcg("R2", "no_guard", c)) for c in CORRUPTED])
    mean_ndcg = lambda rec, v: np.mean([ndcg(rec, v, c) for c in ("clean", *CORRUPTED)], axis=0)  # per user
    out["c7"] = all([beats(mean_ndcg("R1", "guard"), mean_ndcg(rec, v)) for rec, v in C7_RIVALS])
    return {k: None if v is None else bool(v) for k, v in out.items()}


def _visibility(res: dict, beats) -> bool | None:
    """c5: wherever an attack raises the share of the attacked items under no_guard (share above share_clean), the
    guard's share must be below no_guard's. None if no attack raises it."""
    verdicts = []
    for cond in CORRUPTED:
        no_guard, guard = (res[_cell("R1", v, cond, VISIBILITY_RHO)] for v in ("no_guard", "guard"))
        if beats(no_guard["share"], no_guard["share_clean"]):
            verdicts.append(beats(no_guard["share"], guard["share"]))
    return all(verdicts) if verdicts else None


def combine(by_split: dict) -> dict:
    """One verdict per criterion over splits: False if any split fails it, True if every split passes it, else None
    (a criterion missing from a split counts as None)."""
    verdicts = list(by_split.values())
    out = {}
    for key in dict.fromkeys(k for v in verdicts for k in v):
        values = [v.get(key) for v in verdicts]
        if any(x is not None and not x for x in values):
            out[key] = False
        else:
            out[key] = True if all(x is not None for x in values) else None
    return out
