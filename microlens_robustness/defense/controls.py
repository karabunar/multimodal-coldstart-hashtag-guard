import torch

SALT = 7919  # keeps control randomness independent of the corruption stream (same seed, different draws)

from microlens_robustness.defense.policy import soft_scale


def shuffled_scale(s, tau, temp, seed):
    """Same policy, but alignment scores are permuted across items."""
    g = torch.Generator().manual_seed(seed + SALT)
    return soft_scale(s[torch.randperm(len(s), generator=g)], tau, temp)


def constant_scale(n: int, c: float) -> torch.Tensor:
    return torch.full((n,), float(c))


def calibrate_constant(real_scale: torch.Tensor) -> float:
    return real_scale.mean().item()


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
