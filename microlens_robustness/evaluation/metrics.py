import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def rank_metrics(scores: torch.Tensor, targets: list[set], ks=(10, 20, 50)) -> dict[str, np.ndarray]:
    """Per-user Recall@k, NDCG@k and MRR. `targets` holds candidate column indices."""
    U, C = scores.shape
    rel = torch.zeros(U, C, device=scores.device, dtype=torch.float64)
    for u, t in enumerate(targets):
        rel[u, list(t)] = 1.0
    hit = rel.gather(1, scores.argsort(dim=1, descending=True))
    n_t = rel.sum(1)
    first = (hit.cumsum(1) == 0).sum(1)  # 0-based rank of the first hit; C if none
    out = {"mrr": torch.where(first < C, 1.0 / (first + 1).double(), torch.zeros(U, device=scores.device, dtype=torch.float64))}
    disc = 1.0 / torch.log2(torch.arange(2, C + 2, device=scores.device, dtype=torch.float64))
    for k in ks:
        kk = min(k, C)
        out[f"recall@{k}"] = hit[:, :kk].sum(1) / n_t
        ideal = disc.cumsum(0)[(n_t.clamp(max=kk) - 1).long()]
        out[f"ndcg@{k}"] = (hit[:, :kk] * disc[:kk]).sum(1) / ideal
    return {k: v.cpu().numpy() for k, v in out.items()}


def bootstrap_ci(values, n=1000, seed=0):
    """(mean, lo, hi) with a 95% percentile interval over resampled users."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a, b, n=1000, seed=0):
    """Bootstrap the per-user difference a - b."""
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n, seed)


def auroc(scores, labels) -> float:
    """AUROC of a detector: `labels` 1 = positive, higher `scores` = more positive."""
    return float(roc_auc_score(labels, scores))
