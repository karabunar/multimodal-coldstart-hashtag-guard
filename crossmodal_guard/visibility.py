"""Measures of what the guard layer catches."""
import numpy as np

from .tags import parse_title, tag_key


def tag_detection(guard, scenario, rows, visual) -> tuple[np.ndarray, np.ndarray]:
    """(-score, is_injected) for every hashtag of every row, scored against `visual` [n_items, d].
    A tag key repeated within a row counts once. Rows without a title string or a visual embedding are skipped."""
    items = []  # (row, templated tag strings, injected flags)
    for row in rows.tolist():
        title = scenario.titles[row]
        if title is None or not visual[row].any():
            continue
        first = {}
        for tag in parse_title(title).tags:
            first.setdefault(tag_key(tag), tag)
        if first:
            added = scenario.injected.get(row, frozenset())
            items.append((row, [guard.template.format(t) for t in first.values()], [k in added for k in first]))
    if not items:
        return np.empty(0), np.empty(0, dtype=bool)
    guard.text_cache([t for _, texts, _ in items for t in texts])  # encode in full batches, not item by item
    scores = [-guard.score_text(guard.text_cache(texts), visual[row]).cpu().numpy() for row, texts, _ in items]
    return np.concatenate(scores), np.array([f for _, _, flags in items for f in flags])
