"""Corruption conditions that keep each item's title string in step with its text embedding."""
from dataclasses import dataclass

import torch

from crossmodal_guard.corrupt import _choose, clickbait, drop_modality
from crossmodal_guard.tags import join_title, parse_title, ranked_tags, tag_key

CORRUPTED = ("spam_popular", "spam_rare", "clickbait", "random_swap")
CONDITIONS = ("clean", *CORRUPTED, "drop_text", "drop_visual")


@dataclass(frozen=True)
class Scenario:
    name: str
    feats: dict
    titles: dict[int, str | None]  # keyed by the evaluated rows only; None = no title string exists
    injected: dict[int, frozenset[str]]  # row -> tag keys added by spam
    attacked: torch.Tensor  # bool [n_items]
    guard_on: bool


def tag_pools(titles_by_row: dict[int, str], warm_rows) -> dict:
    ranked = ranked_tags(titles_by_row, warm_rows)
    return {"popular": ranked[:50], "rare": ranked[50:500]}


def _spam(feats, chosen, titles, pool, text_cache, seed, k=5):
    """Append up to k pool tags the item lacks to each chosen title (edits `titles`)."""
    g = torch.Generator().manual_seed(seed + 1)
    injected, changed = {}, []
    for r in chosen:
        own = {tag_key(t) for t in parse_title(titles[r]).tags}
        free = [t for t in pool if tag_key(t) not in own]
        new = [free[i] for i in torch.randperm(len(free), generator=g)[:k].tolist()]
        injected[r] = frozenset(map(tag_key, new))
        if new:
            titles[r] = join_title(titles[r].strip(), new)
            changed.append(r)
    out = dict(feats)
    if changed:
        out["text"] = feats["text"].clone()
        out["text"][changed] = text_cache([titles[r] for r in changed]).to(out["text"])
    return out, injected


def _swap(feats, rows, chosen, titles, titles_by_row, seed):
    """Give each chosen row another row's embedding and title; same donor draw as corrupt.random_swap."""
    g = torch.Generator().manual_seed(seed + 2)
    ids = rows.tolist()
    pos = {r: i for i, r in enumerate(ids)}
    out = dict(feats, text=feats["text"].clone())
    for r in chosen:
        donor = ids[(pos[r] + 1 + torch.randint(len(ids) - 1, (1,), generator=g).item()) % len(ids)]
        out["text"][r] = feats["text"][donor]
        titles[r] = titles_by_row[donor]
    return out


def build_scenario(name, rho, feats, rows, titles_by_row, pools, prototype, text_cache, seed,
                   spam_k: int = 5) -> Scenario:
    """Corrupt a fraction rho of `rows` under condition `name`; `feats` and `titles_by_row` are not modified.
    A spam condition adds up to `spam_k` tags per item."""
    if name not in CONDITIONS:
        raise ValueError(f"unknown condition: {name}")
    picked = _choose(rows, 0.0 if name == "clean" else rho, seed)
    chosen = picked.tolist()
    attacked = torch.zeros(len(feats["text"]), dtype=torch.bool)
    attacked[picked] = True
    titles = {r: titles_by_row[r] for r in rows.tolist()}
    out, injected = feats, {}
    if name.startswith("spam_"):
        out, injected = _spam(feats, chosen, titles, pools[name.removeprefix("spam_")], text_cache, seed, spam_k)
    elif name == "clickbait":
        out, _ = clickbait(feats, rows, prototype, rho, seed)
        titles.update(dict.fromkeys(chosen))
    elif name == "random_swap":
        out = _swap(feats, rows, chosen, titles, titles_by_row, seed)
    elif name == "drop_text":
        out, _ = drop_modality(feats, rows, "text", rho, seed)
        titles.update(dict.fromkeys(chosen))
    elif name == "drop_visual":  # every visual modality that exists
        for key in [k for k in ("cover", "frames") if k in feats]:
            out, _ = drop_modality(out, rows, key, rho, seed)
    return Scenario(name, out, titles, injected, attacked, guard_on=not name.startswith("drop_"))
