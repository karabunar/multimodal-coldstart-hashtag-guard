"""The guard layer and the baselines and controls it is compared with, applied to one scenario."""
from dataclasses import dataclass, replace

import torch

from .defense import SALT, adaptive_tau, alignment, hard_fallback, visual
from .guard import Decision, Guard
from .scenarios import Scenario
from .tags import join_title, parse_title, tag_key

VARIANTS = ("no_guard", "hard_repair", "drop_all_tags", "blocklist", "random_tags", "shuffled", "guard",
            "guard_tags_only")


@dataclass(frozen=True)
class HardParams:
    pct: float  # percentile of the warm title scores below which the whole title is repaired
    k: int


@dataclass(frozen=True)
class VariantCtx:
    guard: Guard
    warm_rows: torch.Tensor
    hard: HardParams
    blocklist: frozenset[str]  # tag keys


@dataclass(frozen=True)
class Applied:
    feats: dict  # shares unchanged tensors with the scenario: read-only
    present: torch.Tensor  # bool [len(rows)], False = the item has no text
    decisions: dict[int, Decision]  # empty for variants that make no per-tag decision


def apply_variant(name: str, scn: Scenario, rows: torch.Tensor, ctx: VariantCtx, seed: int) -> Applied:
    """What variant `name` lets the recommender see for `rows`; `scn` is not modified.
    `seed` only matters for the random controls."""
    if name not in VARIANTS:
        raise ValueError(f"unknown variant: {name}")
    ids = rows.tolist()
    if name == "no_guard" or not scn.guard_on:
        return Applied(scn.feats, torch.ones(len(ids), dtype=torch.bool), {})
    if name == "hard_repair":
        tau = adaptive_tau(ctx.guard.warm_scores, ctx.hard.pct)
        scores = alignment(scn.feats, rows, ctx.guard.mu)
        out = hard_fallback(scn.feats, rows, scores, tau, ctx.warm_rows, ctx.hard.k)
        return Applied(out, torch.ones(len(ids), dtype=torch.bool), {})
    if name == "drop_all_tags":
        return _remove_tags(scn, ids, ctx.guard, lambda tag: True)
    if name == "blocklist":
        return _remove_tags(scn, ids, ctx.guard, lambda tag: tag_key(tag) in ctx.blocklist)
    vis = visual(scn.feats)
    _encode_tags(ctx.guard, scn, ids)
    use_fallback = name != "guard_tags_only"
    decisions = {r: ctx.guard.check(scn.titles[r], scn.feats["text"][r], vis[r], use_fallback) for r in ids}
    if name in ("random_tags", "shuffled"):
        decisions = _control(name, scn, vis, ctx.guard, decisions, seed)
    text = torch.stack([decisions[r].text for r in ids])
    present = torch.tensor([decisions[r].text_present for r in ids])
    return Applied(_with_text(scn.feats, ids, text), present, decisions)


def _with_text(feats: dict, ids: list[int], text: torch.Tensor) -> dict:
    out = dict(feats, text=feats["text"].clone())
    out["text"][ids] = text.to(out["text"])
    return out


def _remove_tags(scn: Scenario, ids: list[int], guard: Guard, removes) -> Applied:
    """Re-encode every title that loses a tag. A title with nothing left takes the guard's fallback, as an empty
    title does in Guard.check (owner-approved deviation, docs/guard_deviations.md); without a visual it has no text."""
    remaining = {}
    for r in ids:
        if scn.titles[r] is None:
            continue
        title = parse_title(scn.titles[r])
        kept = [t for t in title.tags if not removes(t)]
        if len(kept) < len(title.tags):
            remaining[r] = join_title(title.body, kept)
    out = dict(scn.feats, text=scn.feats["text"].clone())
    encoded = [r for r, s in remaining.items() if s]
    if encoded:
        out["text"][encoded] = guard.text_cache([remaining[r] for r in encoded]).to(out["text"])
    present = {r: True for r in ids}
    vis = visual(scn.feats)
    for r in [r for r, s in remaining.items() if not s]:
        if vis[r].any():
            decision = guard.fall_back(None, (), scn.feats["text"][r], vis[r])
            out["text"][r], present[r] = decision.text, decision.text_present
        else:
            out["text"][r], present[r] = 0, False
    return Applied(out, torch.tensor([present[r] for r in ids]), {})


def _encode_tags(guard: Guard, scn: Scenario, ids: list[int]) -> None:
    """Fill the text cache with all tags at once, so that Guard.check does not encode them item by item."""
    tags = [guard.template.format(t) for r in ids if scn.titles[r] is not None
            for t in parse_title(scn.titles[r]).tags]
    if tags:
        guard.text_cache(tags)


def _control(name: str, scn: Scenario, vis: torch.Tensor, guard: Guard, real: dict[int, Decision],
             seed: int) -> dict[int, Decision]:
    """The guard's decisions with its information destroyed: which tags are dropped and which items fall back
    no longer depend on the item. Items without a visual are kept, as by the guard."""
    g = torch.Generator().manual_seed(seed + SALT)
    has_visual = vis[list(real)].any(1).tolist()
    judged = [r for r, ok in zip(real, has_visual) if ok]
    redrop = _random_drops if name == "random_tags" else _shuffled_drops
    tags = redrop(guard, {r: real[r].tags for r in judged}, g)
    titles = _remaining_titles(scn, tags)
    changed = [s for s in titles.values() if s]
    if changed:
        guard.text_cache(changed)  # one batch
    empty = {r for r, s in titles.items() if s == ""}
    if name == "random_tags":
        scores = dict.fromkeys(judged)  # nothing is scored
        low = _random_fallbacks(judged, empty, sum(_falls_back(real[r]) for r in judged), g)
    else:
        scores = _permute({r: real[r].title_score for r in judged}, g)
        low = {r for r, s in scores.items() if s is None or s < guard.title_tau}

    out = dict(real)
    for r in judged:
        text_emb, score = scn.feats["text"][r], None if r in empty else scores[r]
        if r in empty or r in low:
            out[r] = guard.finish(guard.fall_back(score, tags[r], text_emb, vis[r]), scn.titles[r], text_emb)
            continue
        text = text_emb if titles[r] is None else guard.text_cache([titles[r]])[0].to(text_emb)
        action = "clean" if any(t.dropped for t in tags[r]) else "keep"
        out[r] = Decision(action, score, tags[r], text, True)
    return out


def _random_drops(guard: Guard, tags: dict, g: torch.Generator) -> dict:
    """Each item loses as many tags as under the guard, picked at random among its own."""
    out = {}
    for r, own in tags.items():
        picked = set(torch.randperm(len(own), generator=g)[:sum(t.dropped for t in own)].tolist())
        out[r] = tuple(replace(t, dropped=i in picked) for i, t in enumerate(own))
    return out


def _shuffled_drops(guard: Guard, tags: dict, g: torch.Generator) -> dict:
    """Tag scores permuted over all tags of all items, then thresholded as by the guard."""
    scores = _permute({(r, i): t.score for r, own in tags.items() for i, t in enumerate(own)}, g)
    out = {}
    for r, own in tags.items():
        drawn = [scores[r, i] for i in range(len(own))]
        out[r] = tuple(replace(t, score=s, dropped=d) for t, s, d in zip(own, drawn, guard.flags(drawn)))
    return out


def _permute(values: dict, g: torch.Generator) -> dict:
    old = list(values.values())
    return dict(zip(values, (old[i] for i in torch.randperm(len(old), generator=g).tolist())))


def _remaining_titles(scn: Scenario, tags: dict) -> dict[int, str | None]:
    """Per item: the string left to encode, "" if nothing is left, None if the original embedding stays
    (no title string, or no tag dropped). Mirrors Guard.check."""
    out = {}
    for r, own in tags.items():
        out[r] = None
        if scn.titles[r] is not None:
            remaining = join_title(parse_title(scn.titles[r]).body, [t.tag for t in own if not t.dropped])
            if not remaining or any(t.dropped for t in own):
                out[r] = remaining
    return out


def _falls_back(decision: Decision) -> bool:
    return decision.action in ("repair", "visual_only")


def _random_fallbacks(ids: list[int], empty: set[int], target: int, g: torch.Generator) -> set[int]:
    """`target` items fall back: those left without text, the rest drawn at random. An item is only left without
    text if the guard dropped all its tags too, so len(empty) <= target."""
    others = [r for r in ids if r not in empty]
    return empty | {others[i] for i in torch.randperm(len(others), generator=g)[:target - len(empty)].tolist()}
