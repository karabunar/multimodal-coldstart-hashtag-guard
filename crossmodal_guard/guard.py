"""Guard layer in front of a content-based recommender."""
import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .defense import adaptive_tau, alignment, hub_mean, visual
from .tags import join_title, parse_title

ENCODE_BATCH = 256
FALLBACKS = ("repair", "visual_only")


class TextCache:
    """Unit-norm text embeddings, encoding each distinct string once. With `max_size` (for free user input) only
    the most recently used strings are kept; a dropped string is encoded again when it comes back."""

    def __init__(self, encode_fn, max_size: int | None = None):
        if max_size is not None and max_size < 1:
            raise ValueError(f"max_size must be positive or None, got {max_size}")
        self.encode_fn, self.max_size, self._cache = encode_fn, max_size, {}

    def __len__(self) -> int:
        return len(self._cache)

    def __call__(self, texts: list[str]) -> torch.Tensor:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot encode an empty string")
        new = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for start in range(0, len(new), ENCODE_BATCH):
            batch = new[start:start + ENCODE_BATCH]
            embs = F.normalize(self.encode_fn(batch), dim=1)
            if self.max_size is not None:  # rows with their own memory, so that dropping one frees it
                embs = [e.clone() for e in embs]
            self._cache.update(zip(batch, embs))
        out = torch.stack([self._cache[t] for t in texts])
        if self.max_size is not None:
            for t in dict.fromkeys(texts):  # most recently used last
                self._cache[t] = self._cache.pop(t)
            for t in list(self._cache)[:max(0, len(self._cache) - self.max_size)]:
                del self._cache[t]
        return out


@dataclass(frozen=True)
class GuardParams:
    tag_pct: float
    title_pct: float
    fallback: str
    k: int = 10

    def __post_init__(self):
        if self.fallback not in FALLBACKS:
            raise ValueError(f"fallback must be one of {FALLBACKS}, got {self.fallback!r}")


@dataclass(frozen=True)
class TagScore:
    tag: str
    score: float
    dropped: bool


@dataclass(frozen=True)
class Decision:
    action: str                 # "keep", "clean", "repair" or "visual_only"
    title_score: float | None   # of the title left after dropping tags; None if nothing was scored
    tags: tuple[TagScore, ...]
    text: torch.Tensor          # text embedding to use; zeros when text_present is False
    text_present: bool


class Guard:
    """Drops hashtags that do not match the video and replaces titles that still do not match.
    Scores are hub-normalised cosines (defense.alignment). Everything is calibrated on warm items only."""

    def __init__(self, params: GuardParams, mu, tag_tau: float, title_tau: float, warm_scores,
                 pool_visual, pool_text, text_cache: TextCache, template: str = "{}"):
        self.params, self.mu, self.tag_tau, self.title_tau = params, mu, tag_tau, title_tau
        self.warm_scores, self.pool_visual, self.pool_text = warm_scores, pool_visual, pool_text
        self.text_cache, self.template = text_cache, template

    @classmethod
    def calibrate(cls, params: GuardParams, feats, warm_rows, titles_by_row: dict[int, str],
                  text_cache: TextCache, template: str = "{}") -> "Guard":
        warm_rows = torch.as_tensor(warm_rows)
        mu, vis = hub_mean(feats, warm_rows), visual(feats)
        warm_scores = alignment(feats, warm_rows, mu)
        pairs = [(row, tag) for row in warm_rows.tolist() for tag in parse_title(titles_by_row[row]).tags]
        if not pairs:
            raise ValueError("warm titles contain no hashtag, cannot calibrate tag_tau")
        rows, tags = zip(*pairs)
        own = vis[list(rows)]
        tag_emb = text_cache([template.format(t) for t in tags]).to(own)
        tag_scores = alignment({"text": tag_emb, "cover": own}, mu=mu)
        return cls(params, mu, adaptive_tau(tag_scores, params.tag_pct), adaptive_tau(warm_scores, params.title_pct),
                   warm_scores, vis[warm_rows], feats["text"][warm_rows], text_cache, template)

    def with_pool(self, feats, rows) -> "Guard":
        """The same calibration, with repair searching only the items in `rows` (copied out of `feats`)."""
        rows = torch.as_tensor(rows)
        out = copy.copy(self)
        out.pool_visual, out.pool_text = visual(feats)[rows], feats["text"][rows]
        return out

    def score_text(self, text: torch.Tensor, visual: torch.Tensor) -> torch.Tensor:
        """Score of each row of `text` [N, d] against one visual embedding [d], on the device of `visual`."""
        text = text.to(visual)
        return alignment({"text": text, "cover": visual.expand_as(text)}, mu=self.mu)

    def check(self, title: str | None, text_emb: torch.Tensor, visual_emb: torch.Tensor,
              use_fallback: bool = True) -> Decision:
        """Decide what text one item may use. Without a `title` string only `text_emb` itself is judged.
        With `use_fallback=False` (tags only) the title is never replaced."""
        if not visual_emb.any():  # nothing to compare against
            return Decision("keep", None, (), text_emb, True)
        tags, text, dropped = (), text_emb, False
        if title is not None:
            parsed = parse_title(title)
            tags = self._score_tags(parsed.tags, visual_emb)
            kept = [t.tag for t in tags if not t.dropped]
            dropped = len(kept) < len(tags)
            remaining = join_title(parsed.body, kept)
            if not remaining:
                text = None
            elif dropped:
                text = self.text_cache([remaining])[0].to(text_emb)
        score = None if text is None else self.score_text(text[None], visual_emb).item()
        if score is not None and (not use_fallback or score >= self.title_tau):
            return Decision("clean" if dropped else "keep", score, tags, text, True)
        return self.fall_back(score, tags, text_emb, visual_emb, use_fallback)

    def fall_back(self, score: float | None, tags: tuple[TagScore, ...], text_emb: torch.Tensor,
                  visual_emb: torch.Tensor, use_fallback: bool = True) -> Decision:
        """The decision for an item whose title cannot be used: neighbour text under "repair", else no text."""
        if use_fallback and self.params.fallback == "repair":
            return Decision("repair", score, tags, self._neighbour_text(visual_emb).to(text_emb), True)
        return Decision("visual_only", score, tags, torch.zeros_like(text_emb), False)

    def _score_tags(self, tags: tuple[str, ...], visual_emb) -> tuple[TagScore, ...]:
        if not tags:
            return ()
        scores = self.score_text(self.text_cache([self.template.format(t) for t in tags]), visual_emb)
        scores = scores.tolist()
        return tuple(TagScore(t, s, d) for t, s, d in zip(tags, scores, self.flags(scores)))

    def flags(self, scores: list[float]) -> list[bool]:
        """Which of one item's tags, given their scores, are dropped."""
        return [s < self.tag_tau for s in scores]

    def finish(self, decision: Decision, title: str | None, text_emb: torch.Tensor) -> Decision:
        """Hook for a fallback decision made outside check (the controls); unchanged here."""
        return decision

    def _neighbour_text(self, visual_emb) -> torch.Tensor:
        """Mean text of the k visually nearest warm items (as in defense.hard_fallback)."""
        sims = F.normalize(self.pool_visual, dim=1) @ F.normalize(visual_emb.to(self.pool_visual), dim=0)
        nearest = sims.topk(min(self.params.k, len(sims))).indices
        return F.normalize(self.pool_text[nearest].mean(0), dim=0)
