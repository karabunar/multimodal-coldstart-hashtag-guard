import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def rank_metrics(scores: torch.Tensor, targets: list[set], ks=(10, 20, 50)) -> dict[str, np.ndarray]:
    """Per-user Recall@k, NDCG@k and MRR. `targets` holds candidate column indices."""
    order = scores.argsort(dim=1, descending=True).cpu().numpy()
    out = {"mrr": np.zeros(len(targets))}
    for k in ks:
        out[f"recall@{k}"] = np.zeros(len(targets))
        out[f"ndcg@{k}"] = np.zeros(len(targets))
    for u, tgt in enumerate(targets):
        hit = np.array([c in tgt for c in order[u]], dtype=float)
        pos = np.flatnonzero(hit)
        out["mrr"][u] = 1.0 / (pos[0] + 1) if len(pos) else 0.0
        for k in ks:
            kk = min(k, len(hit))
            out[f"recall@{k}"][u] = hit[:kk].sum() / len(tgt)
            disc = 1.0 / np.log2(np.arange(2, kk + 2))
            ideal = disc[: min(len(tgt), kk)].sum()
            out[f"ndcg@{k}"][u] = (hit[:kk] * disc).sum() / ideal
    return out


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
