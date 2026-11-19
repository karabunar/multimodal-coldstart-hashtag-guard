import torch
import torch.nn as nn


class Recommender(nn.Module):
    """Per-modality MLP towers; with >1 modality, a softmax gate over the raw features weights them."""

    def __init__(self, modalities: list[str], dim_in: int = 512, dim: int = 128):
        super().__init__()
        self.modalities = modalities
        self.towers = nn.ModuleDict(
            {m: nn.Sequential(nn.Linear(dim_in, dim), nn.ReLU(), nn.Linear(dim, dim)) for m in modalities})
        self.gate = nn.Linear(len(modalities) * dim_in, len(modalities)) if len(modalities) > 1 else None
        self.user_proj = nn.Linear(dim, dim)

    def item_embed(self, feats, rows, text_scale=None):
        x = [feats[m][rows] for m in self.modalities]
        embs = torch.stack([self.towers[m](xi) for m, xi in zip(self.modalities, x)], dim=1)  # [R, M, d]
        if self.gate is None:
            w = torch.ones(len(rows), 1, device=embs.device)
        else:
            w = torch.softmax(self.gate(torch.cat(x, dim=1)), dim=1)
        if text_scale is not None and "text" in self.modalities:
            t = self.modalities.index("text")
            w = torch.cat([w[:, :t], w[:, t:t + 1] * text_scale.unsqueeze(1), w[:, t + 1:]], dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-8)
        return (w.unsqueeze(2) * embs).sum(1), w

    def user_embed(self, item_embs):
        return self.user_proj(torch.stack([e.mean(0) for e in item_embs]))

    @staticmethod
    def score(user_embs, item_embs):
        return user_embs @ item_embs.T
