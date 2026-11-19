import torch
import torch.nn.functional as F

from microlens_robustness.defense.alignment import visual


def soft_scale(s: torch.Tensor, tau: float, temp: float = 0.05) -> torch.Tensor:
    """Text-weight multiplier in (0,1): near 1 well above tau, near 0 well below."""
    return torch.sigmoid((s - tau) / temp)


def hard_fallback(feats, rows, s, tau, warm_rows, k=10):
    """For rows with s < tau, swap the text feature for the mean text of the k visually nearest warm items."""
    out = {key: v.clone() for key, v in feats.items()}
    low = rows[(s < tau).to(rows.device)]
    if len(low):
        vis, warm = F.normalize(visual(feats), dim=1), torch.as_tensor(warm_rows)
        nn_idx = (vis[low] @ vis[warm].T).topk(min(k, len(warm)), dim=1).indices
        out["text"][low] = F.normalize(feats["text"][warm][nn_idx].mean(1), dim=1)
    return out
