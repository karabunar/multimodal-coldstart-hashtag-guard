import numpy as np
import torch
import torch.nn.functional as F


def visual(feats) -> torch.Tensor:
    """Frames embedding, with the cover standing in for items that have no frames."""
    if "frames" not in feats:
        return feats["cover"]
    missing = feats["frames"].abs().sum(1, keepdim=True) == 0
    return torch.where(missing, feats["cover"], feats["frames"])


def alignment(feats, rows=None) -> torch.Tensor:
    """Cosine between the text and visual embeddings (0 for a zero vector, never NaN)."""
    t, v = feats["text"], visual(feats)
    if rows is not None:
        t, v = t[rows], v[rows]
    return F.cosine_similarity(t, v, dim=1)


def adaptive_tau(s_warm: torch.Tensor, pct: float = 10.0) -> float:
    return float(np.percentile(s_warm.cpu().numpy(), pct))
