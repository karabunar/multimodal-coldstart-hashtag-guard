"""Measures of what the guard layer catches, and of the exposure attacked items gain."""
from collections import Counter

import numpy as np
import torch

from .tags import parse_title, tag_key


def top_k(scores: torch.Tensor, k: int = 20) -> torch.Tensor:
    """Column indices [U, min(k, C)] of each user's highest scores; ties go to the lower column."""
    return torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]


def share_in(top: torch.Tensor, attacked: torch.Tensor) -> np.ndarray:
    """Per user, the fraction of the list `top` (see top_k) taken by attacked candidates."""
    hits = attacked.to(top.device)[top].sum(1, dtype=torch.float64)
    return (hits / top.shape[1]).cpu().numpy()


def exposure_share(scores: torch.Tensor, attacked: torch.Tensor, k: int = 20) -> np.ndarray:
    """Per user, attacked candidates in the top k divided by min(k, C). `attacked` [C] is bool."""
    return share_in(top_k(scores, k), attacked)


def lift(method_attack: np.ndarray, base_clean: np.ndarray) -> float:
    """Mean share of the attacked items under a method relative to their mean share in the clean ranking; nan if
    they never appear there."""
    base = float(np.mean(base_clean))
    return float(np.mean(method_attack)) / base if base else float("nan")


def _judged_tags(scenario, rows, visual) -> list[tuple[int, dict[str, str], list[bool]]]:
    """(row, {tag key: first spelling}, injected flag per key) for every row with a title string, a visual embedding
    and at least one hashtag. A tag key repeated within a row counts once."""
    items = []
    for row in rows.tolist():
        title = scenario.titles[row]
        if title is None or not visual[row].any():
            continue
        first = {}
        for tag in parse_title(title).tags:
            first.setdefault(tag_key(tag), tag)
        if first:
            added = scenario.injected.get(row, frozenset())
            items.append((row, first, [k in added for k in first]))
    return items


def tag_detection(guard, scenario, rows, visual) -> tuple[np.ndarray, np.ndarray]:
    """(-score, is_injected) for every hashtag of every row, scored against `visual` [n_items, d].
    A tag key repeated within a row counts once. Rows without a title string or a visual embedding are skipped."""
    items = [(row, [guard.template.format(t) for t in first.values()], flags)
             for row, first, flags in _judged_tags(scenario, rows, visual)]
    if not items:
        return np.empty(0), np.empty(0, dtype=bool)
    guard.text_cache([t for _, texts, _ in items for t in texts])  # encode in full batches, not item by item
    scores = [-guard.score_text(guard.text_cache(texts), visual[row]).cpu().numpy() for row, texts, _ in items]
    return np.concatenate(scores), np.array([f for _, _, flags in items for f in flags])


def warm_tag_counts(titles_by_row: dict[int, str], warm_rows) -> Counter:
    """Tag key -> number of the warm titles that contain it."""
    return Counter(key for row in warm_rows for key in {tag_key(t) for t in parse_title(titles_by_row[row]).tags})


def tag_frequency(counts: Counter, scenario, rows, visual) -> tuple[np.ndarray, np.ndarray]:
    """A detector that never looks at the video: (score, is_injected) for the same tags, in the same order, as
    tag_detection, the score being the number of warm titles that contain the tag key (`counts`, see
    warm_tag_counts); higher = more likely injected, as spam tags are drawn from the frequent warm tags."""
    items = _judged_tags(scenario, rows, visual)
    return (np.array([counts[k] for _, first, _ in items for k in first], dtype=float),
            np.array([f for _, _, flags in items for f in flags], dtype=bool))
