import random

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def _user_embs(model, feats, id2row, histories, text_scale=None):
    rows = [[id2row[i] for i in h] for h in histories]
    uniq = sorted({r for h in rows for r in h})
    pos = {r: k for k, r in enumerate(uniq)}
    emb, _ = model.item_embed(feats, torch.tensor(uniq, device=feats["text"].device))
    return model.user_embed([emb[[pos[r] for r in h]] for h in rows])


def train(model, feats, examples, id2row, cfg, seed=0) -> list[float]:
    """In-batch sampled-softmax training on (history, positive) pairs. Returns mean loss per epoch."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    dev = feats["text"].device
    model.to(dev).train()
    losses = []
    for _ in range(cfg["epochs"]):
        order = list(range(len(examples)))
        rng.shuffle(order)
        tot, n = 0.0, 0
        for s in range(0, len(order), cfg["batch_size"]):
            batch = [examples[i] for i in order[s:s + cfg["batch_size"]]]
            u = _user_embs(model, feats, id2row, [h for h, _ in batch])
            pos_rows = torch.tensor([id2row[p] for _, p in batch], device=dev)
            p, _ = model.item_embed(feats, pos_rows)
            loss = F.cross_entropy(model.score(u, p), torch.arange(len(batch), device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + loss.item(), n + 1
        losses.append(tot / n)
    return losses


@torch.no_grad()
def user_matrix(model, feats, id2row, histories) -> torch.Tensor:
    model.eval()
    return _user_embs(model, feats, id2row, histories)


@torch.no_grad()
def candidate_scores(model, users, feats, cand_rows, text_scale=None) -> torch.Tensor:
    model.eval()
    cand, _ = model.item_embed(feats, cand_rows, text_scale)
    return model.score(users, cand)


def rank_scores(model, feats, id2row, histories, cand_rows, text_scale=None) -> torch.Tensor:
    """Scores [U, C]. Histories use their own (warm) features; text_scale applies to candidates only."""
    return candidate_scores(model, user_matrix(model, feats, id2row, histories), feats, cand_rows, text_scale)
