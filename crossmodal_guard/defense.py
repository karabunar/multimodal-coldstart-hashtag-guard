import numpy as np
import torch
import torch.nn.functional as F


def visual(feats) -> torch.Tensor:
    """Frames embedding, with the cover standing in for items that have no frames."""
    if "frames" not in feats:
        return feats["cover"]
    missing = feats["frames"].abs().sum(1, keepdim=True) == 0
    return torch.where(missing, feats["cover"], feats["frames"])


def hub_mean(feats, rows) -> torch.Tensor:
    """Mean unit visual embedding of the reference rows (the 'hub' direction generic texts point at)."""
    return F.normalize(visual(feats)[rows], dim=1).mean(0)


def alignment(feats, rows=None, mu=None) -> torch.Tensor:
    """Cosine between the text and visual embeddings (0 for a zero vector, never NaN).
    With `mu` (see hub_mean), subtract the text's similarity to the hub so generic texts that resemble every
    video no longer look aligned."""
    t, v = feats["text"], visual(feats)
    if rows is not None:
        t, v = t[rows], v[rows]
    s = F.cosine_similarity(t, v, dim=1)
    return s if mu is None else s - F.normalize(t, dim=1) @ mu.to(t.device)


def adaptive_tau(s_warm: torch.Tensor, pct: float = 10.0) -> float:
    return float(np.percentile(s_warm.cpu().numpy(), pct))


def soft_scale(s: torch.Tensor, tau: float, temp: float = 0.05) -> torch.Tensor:
    """Text-weight multiplier in (0,1): near 1 well above tau, near 0 well below."""
    return torch.sigmoid((s - tau) / temp)


def _swap_low(feats, rows, s, tau, make_text):
    """Copy feats and, for rows with s < tau, replace the text feature with make_text(low_rows)."""
    out = {key: v.clone() for key, v in feats.items()}
    low = rows[(s < tau).to(rows.device)]
    if len(low):
        out["text"][low] = make_text(low)
    return out


def hard_fallback(feats, rows, s, tau, warm_rows, k=10):
    """For rows with s < tau, swap the text feature for the mean text of the k visually nearest warm items."""
    vis, warm = F.normalize(visual(feats), dim=1), torch.as_tensor(warm_rows)

    def nearest_mean(low):
        nn_idx = (vis[low] @ vis[warm].T).topk(min(k, len(warm)), dim=1).indices
        return F.normalize(feats["text"][warm][nn_idx].mean(1), dim=1)
    return _swap_low(feats, rows, s, tau, nearest_mean)


def mean_repair(feats, rows, s, tau, warm_rows):
    """Control: same rows, but the global mean text of the warm items (no visual information)."""
    mean_text = F.normalize(feats["text"][torch.as_tensor(warm_rows)].mean(0), dim=0)
    return _swap_low(feats, rows, s, tau, lambda low: mean_text)


SALT = 7919  # keeps control randomness independent of the corruption stream (same seed, different draws)


def shuffled_scores(s, seed):
    """Alignment scores permuted across items: same distribution, no link to the item."""
    g = torch.Generator().manual_seed(seed + SALT)
    return s[torch.randperm(len(s), generator=g)]


def shuffled_scale(s, tau, temp, seed):
    """Same policy, but alignment scores are permuted across items."""
    return soft_scale(shuffled_scores(s, seed), tau, temp)


def random_gate_scale(fire_rate, n, value, seed):
    """A random fire_rate fraction of items gets `value`; the rest 1."""
    g = torch.Generator().manual_seed(seed + SALT)
    out = torch.ones(n)
    out[torch.randperm(n, generator=g)[:round(fire_rate * n)]] = value
    return out


def matched_gate_value(real_scale: torch.Tensor, fire_rate: float) -> float:
    """Multiplier for fired items so the random gate's mean attenuation equals the real policy's."""
    if fire_rate <= 0:
        return 1.0
    return max(0.0, 1.0 - (1.0 - real_scale.mean().item()) / fire_rate)
