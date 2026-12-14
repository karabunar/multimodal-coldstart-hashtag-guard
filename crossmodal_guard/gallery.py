"""The demo's gallery and what it costs: the demo's repair searches a sample of the warm videos, not all of them. The gap is measured on the cold-validation items of split 0 only."""
import random
from pathlib import Path

import numpy as np
import torch

from .evaluation import paired_bootstrap
from .experiment import K, Inputs, Split, evaluate
from .guard import GuardParams
from .model import Recommender
from .tuning import CONDITIONS, RHO
from .variants import HardParams

SPLIT_SEED = 0
GALLERY_SIZE, GALLERY_SEED = 2000, 0


def sample_gallery(warm_rows: torch.Tensor, n: int = GALLERY_SIZE, seed: int = GALLERY_SEED) -> torch.Tensor:
    """`n` warm rows drawn at random, sorted."""
    return torch.tensor(sorted(random.Random(seed).sample(sorted(warm_rows.tolist()), n)))


def load_fusion(directory, split_seed: int, seed: int, cfg, dim_in: int) -> Recommender:
    """A fusion model saved by scripts/tune.py --version 1."""
    weights = torch.load(Path(directory) / f"split{split_seed}_seed{seed}_fusion.pt", map_location="cpu",
                         weights_only=True)
    model = Recommender(list(cfg["modalities"]), dim_in, cfg["dim"])
    model.load_state_dict(weights)
    return model.eval()


def measure_gap(inputs: Inputs, split: Split, models: dict, params: GuardParams, hard: HardParams, template: str,
                gallery_rows: torch.Tensor, n_boot: int) -> dict:
    """NDCG@20 of R1 on the cold-validation items under the guard, with repair searching all warm items ("full") or
    `gallery_rows` only ("gallery"), clean and on the four corrupted conditions. "ci" is the paired-bootstrap 95%
    interval over users of gallery - full. no_guard is reported for reference."""
    def run(variants, pool_rows):
        return evaluate(inputs, split, "val", models, params, hard, CONDITIONS, (RHO,), variants, ("R1",), template,
                        pool_rows=pool_rows)

    full, small = run(("no_guard", "guard"), None), run(("guard",), gallery_rows)
    conditions = {}
    for cond in CONDITIONS:
        rho = 0.0 if cond == "clean" else RHO
        a, b = small[("R1", "guard", cond, rho)]["ndcg"], full[("R1", "guard", cond, rho)]["ndcg"]
        diff = float(np.mean(a) - np.mean(b))
        _, lo, hi = paired_bootstrap(a, b, n_boot)
        conditions[cond] = {"no_guard": float(np.mean(full[("R1", "no_guard", cond, rho)]["ndcg"])),
                            "full": float(np.mean(b)), "gallery": float(np.mean(a)), "diff": diff,
                            "ci": [lo, hi], "rel": diff / float(np.mean(b))}
    return {"split": split.seed, "pool": "val", "rec": "R1", "metric": f"ndcg@{K}", "rho": RHO,
            "train_seeds": sorted(models), "n_users": len(a), "warm_size": len(split.warm_rows),
            "gallery_size": len(gallery_rows), "conditions": conditions}
