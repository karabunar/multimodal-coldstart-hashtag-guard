"""The two content-based recommenders the guard layer plugs in front of.

Both expose score(histories, feats, cand_rows, present) -> [U, C]. Users are built from the warm features given at
construction, candidates from `feats`; present[c] = False means candidate c has no text.
"""
import torch
import torch.nn.functional as F

from crossmodal_guard.defense import visual
from crossmodal_guard.model import candidate_scores, user_matrix


class GatedFusion:
    """A trained Recommender; an absent text gets gate weight 0.
    A text-only model therefore has nothing left for an absent candidate and scores it 0."""

    def __init__(self, model, feats_warm, id2row):
        self.model, self.feats_warm, self.id2row = model, feats_warm, id2row

    def score(self, histories, feats, cand_rows, present: torch.Tensor) -> torch.Tensor:
        users = user_matrix(self.model, self.feats_warm, self.id2row, histories)
        if "text" not in self.model.modalities or present.all():
            return candidate_scores(self.model, users, feats, cand_rows)
        cand = {m: feats[m][cand_rows] for m in self.model.modalities}  # indexing copies: safe to edit
        present = present.to(cand["text"].device)
        cand["text"][~present] = 0  # the gate reads the raw text too, so zeroing its weight alone is not enough
        rows = torch.arange(len(cand_rows), device=present.device)
        return candidate_scores(self.model, users, cand, rows, text_scale=present.float())


class ContentKNN:
    """Training-free: an item is its unit text plus unit visual, a user the mean of the history items."""

    def __init__(self, feats_warm, id2row):
        self.feats_warm, self.id2row = feats_warm, id2row

    @staticmethod
    def _items(feats, rows, present=None):
        v = F.normalize(visual({m: feats[m][rows] for m in ("cover", "frames") if m in feats}), dim=1)
        if "text" not in feats:
            return v
        t = F.normalize(feats["text"][rows], dim=1)
        if present is not None:
            t = t * present.to(t.device).unsqueeze(1)
        return F.normalize(t + v, dim=1)

    def score(self, histories, feats, cand_rows, present: torch.Tensor) -> torch.Tensor:
        users = torch.stack([self._items(self.feats_warm, [self.id2row[i] for i in h]).mean(0) for h in histories])
        return F.normalize(users, dim=1) @ self._items(feats, cand_rows, present).T
