"""Criteria of the one-shot confirmation of the second guard version: c1..c7 of the first version, with the second
version as the guard, and two comparisons with the first ("guard_v1" in the results)."""
import numpy as np
import pandas as pd

from .criteria import RHO, judge, required_keys
from .evaluation import paired_bootstrap
from .scenarios import CORRUPTED

V1 = "guard_v1"


def required_comparison_keys() -> list[tuple]:
    extra = [("R1", v, c, 0.0 if c == "clean" else RHO) for v in ("guard", V1) for c in ("clean", *CORRUPTED)]
    return list(dict.fromkeys([*required_keys(), *extra]))


def _mean_corrupted(res: dict, variant: str) -> np.ndarray:
    return np.mean([res[("R1", variant, c, RHO)]["ndcg"] for c in CORRUPTED], axis=0)  # per user


def judge_comparison(res: dict, n_boot: int = 1000) -> dict[str, bool | None]:
    """c1..c9 for one split. c8: beats the first version on clean data; c9: beats it on the mean of the four
    corrupted conditions. KeyError if a cell is missing."""
    missing = [k for k in required_comparison_keys() if k not in res]
    if missing:
        raise KeyError(f"results lack {len(missing)} cells the criteria need: {missing}")
    beats = lambda a, b: bool(paired_bootstrap(a, b, n_boot)[1] > 0)
    clean = ("R1", "guard", "clean", 0.0), ("R1", V1, "clean", 0.0)
    return {**judge(res, n_boot), "c8": beats(res[clean[0]]["ndcg"], res[clean[1]]["ndcg"]),
            "c9": beats(_mean_corrupted(res, "guard"), _mean_corrupted(res, V1))}


def comparison_table(res: dict, n_boot: int = 1000) -> pd.DataFrame:
    """Every cell with its mean NDCG@20 and share, and the paired differences from no_guard and from the guard."""
    rows = []
    for (rec, variant, cond, rho), values in res.items():
        row = {"rec": rec, "variant": variant, "cond": cond, "rho": rho, "n_users": len(values["ndcg"]),
               "ndcg": float(np.mean(values["ndcg"])), "share": float(np.mean(values["share"])),
               "share_clean": float(np.mean(values["share_clean"]))}
        for name, other in (("vs_no_guard", "no_guard"), ("guard_minus", "guard")):
            base = res.get((rec, other, cond, rho))
            if base is None:
                continue
            a, b = (values, base) if name == "vs_no_guard" else (base, values)
            for metric in ("ndcg", "share"):
                diff, lo, hi = paired_bootstrap(a[metric], b[metric], n_boot)
                row.update({f"{name}_{metric}": diff, f"{name}_{metric}_lo": lo, f"{name}_{metric}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)
