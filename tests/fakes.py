"""Fake text encoder shared by the guard-layer tests: a bag of words over a tiny vocabulary."""
import torch

DIM = 8
VOCAB = {"cat": 0, "dog": 1, "car": 2, "food": 3}
UNKNOWN = 7


def basis(name: str) -> torch.Tensor:
    v = torch.zeros(DIM)
    v[VOCAB.get(name, UNKNOWN)] = 1.0
    return v


def encode(texts) -> torch.Tensor:
    return torch.stack([sum((basis(w) for w in t.lower().replace("#", " ").split()), torch.zeros(DIM))
                        for t in texts])
