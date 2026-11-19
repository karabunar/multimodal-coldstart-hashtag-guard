import torch

from microlens_robustness.defense.policy import soft_scale


def shuffled_scale(s, tau, temp, seed):
    """Same policy, but alignment scores are permuted across items."""
    g = torch.Generator().manual_seed(seed)
    return soft_scale(s[torch.randperm(len(s), generator=g)], tau, temp)


def constant_scale(n: int, c: float) -> torch.Tensor:
    return torch.full((n,), float(c))


def calibrate_constant(real_scale: torch.Tensor) -> float:
    return real_scale.mean().item()


def random_gate_scale(fire_rate, n, value, seed):
    """A random fire_rate fraction of items gets `value`; the rest 1."""
    g = torch.Generator().manual_seed(seed)
    out = torch.ones(n)
    out[torch.randperm(n, generator=g)[:round(fire_rate * n)]] = value
    return out
