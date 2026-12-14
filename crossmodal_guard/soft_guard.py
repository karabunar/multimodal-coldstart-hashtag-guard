"""Second version of the guard layer, built to lose less on clean data. The frozen first version (guard.py) is
unchanged.

Three changes, each switchable:
- freq_weight: a tag's score is the percentile of its CLIP alignment minus freq_weight times the percentile of its
  count in warm titles, so a popular tag needs better visual agreement to survive.
- min_tags: tags are only dropped from an item that has at least this many suspicious ones.
- blend: a title below the title threshold is mixed with the neighbour text instead of being replaced by it.
"""
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from .defense import adaptive_tau, alignment, visual
from .guard import Decision, Guard, GuardParams, TagScore, TextCache
from .tags import join_title, parse_title, tag_key


@dataclass(frozen=True)
class SoftGuardParams(GuardParams):
    freq_weight: float = 0.0
    min_tags: int = 1
    blend: float = 1.0  # share of the neighbour text in a repaired title

    def __post_init__(self):
        super().__post_init__()
        if self.freq_weight < 0:
            raise ValueError(f"freq_weight must not be negative, got {self.freq_weight}")
        if self.min_tags < 1:
            raise ValueError(f"min_tags must be at least 1, got {self.min_tags}")
        if not 0 <= self.blend <= 1:
            raise ValueError(f"blend must be in [0, 1], got {self.blend}")


def _share_at_most(sorted_values: np.ndarray, values) -> np.ndarray:
    """Per value, the share of `sorted_values` that is at most that value."""
    return np.searchsorted(sorted_values, np.asarray(values), side="right") / len(sorted_values)


class SoftGuard(Guard):
    """A TagScore here holds the combined score (higher = more trustworthy), not the cosine."""

    @classmethod
    def calibrate(cls, params: SoftGuardParams, feats, warm_rows, titles_by_row: dict[int, str],
                  text_cache: TextCache, template: str = "{}") -> "SoftGuard":
        out = super().calibrate(params, feats, warm_rows, titles_by_row, text_cache, template)
        warm_rows = torch.as_tensor(warm_rows)
        rows, tags = zip(*[(row, tag) for row in warm_rows.tolist() for tag in parse_title(titles_by_row[row]).tags])
        out.tag_counts = Counter(map(tag_key, tags))
        out.sorted_counts = np.sort([out.tag_counts[tag_key(t)] for t in tags])
        own = visual(feats)[list(rows)]
        emb = text_cache([template.format(t) for t in tags]).to(own)
        raw = alignment({"text": emb, "cover": own}, mu=out.mu).cpu().numpy()
        out.sorted_clip = np.sort(raw)
        # a warm tag is judged without its own occurrence, as a tag of a cold item is
        freq = _share_at_most(out.sorted_counts, [out.tag_counts[tag_key(t)] - 1 for t in tags])
        combined = _share_at_most(out.sorted_clip, raw) - params.freq_weight * freq
        out.tag_tau = adaptive_tau(torch.from_numpy(combined), params.tag_pct)
        return out

    def frequency(self, tags) -> np.ndarray:
        """Share of warm tag occurrences whose tag is at most as common as each of `tags`; 0 for an unseen tag."""
        return _share_at_most(self.sorted_counts, [self.tag_counts[tag_key(t)] for t in tags])

    def _score_tags(self, tags: tuple[str, ...], visual_emb) -> tuple[TagScore, ...]:
        if not tags:
            return ()
        raw = self.score_text(self.text_cache([self.template.format(t) for t in tags]), visual_emb).cpu().numpy()
        combined = (_share_at_most(self.sorted_clip, raw) - self.params.freq_weight * self.frequency(tags)).tolist()
        return tuple(TagScore(t, s, d) for t, s, d in zip(tags, combined, self.flags(combined)))

    def flags(self, scores: list[float]) -> list[bool]:
        low = super().flags(scores)
        return low if sum(low) >= self.params.min_tags else [False] * len(low)

    def check(self, title: str | None, text_emb: torch.Tensor, visual_emb: torch.Tensor,
              use_fallback: bool = True) -> Decision:
        return self.finish(super().check(title, text_emb, visual_emb, use_fallback), title, text_emb)

    def finish(self, decision: Decision, title: str | None, text_emb: torch.Tensor) -> Decision:
        """Mix the neighbour text of a repaired item with what is left of its own title, if anything is."""
        if decision.action != "repair" or self.params.blend == 1:
            return decision
        own = text_emb
        if title is not None:
            parsed = parse_title(title)
            remaining = join_title(parsed.body, [t.tag for t in decision.tags if not t.dropped])
            if not remaining:
                return decision
            if any(t.dropped for t in decision.tags):
                own = self.text_cache([remaining])[0].to(text_emb)
        mixed = (1 - self.params.blend) * F.normalize(own, dim=0) + self.params.blend * decision.text
        return replace(decision, text=F.normalize(mixed, dim=0))
