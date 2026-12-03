"""Inputs and item splits of the guard-layer experiments."""
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .corrupt import make_prototype
from .data import build_index, clip_encoders, load_feats, load_pairs, load_titles, load_views, split_items
from .guard import TextCache
from .scenarios import tag_pools


@dataclass(frozen=True)
class Inputs:
    feats: dict  # modality -> [n_items, d] on the experiment device
    ids: list[int]
    id2row: dict[int, int]
    titles_by_row: dict[int, str]
    views_by_row: dict[int, int]
    histories: list[list[int]]  # item ids, one list per user
    text_cache: TextCache


@dataclass(frozen=True)
class Split:
    seed: int
    warm: set[int]  # item ids
    val: set[int]
    test: set[int]
    warm_rows: torch.Tensor  # sorted feature rows, on CPU
    val_rows: torch.Tensor
    test_rows: torch.Tensor
    pools: dict[str, list[str]]  # spam tags, from warm titles only
    prototype: torch.Tensor  # clickbait text embedding, from warm items only


def load_inputs(cfg, device) -> Inputs:
    raw = cfg["paths"]["raw"]
    feats, ids = load_feats(cfg["paths"]["cache"])
    titles = load_titles(f"{raw}/MicroLens-50k_titles.csv")
    sorted_ids, id2row = build_index(titles)
    assert sorted_ids == ids, "cache ids do not match titles; re-run extract_features.py"
    views = load_views(f"{raw}/MicroLens-50k_likes_and_views.txt")
    encode_text, _ = clip_encoders(device)
    return Inputs({k: v.to(device) for k, v in feats.items()}, ids, id2row,
                  {id2row[i]: t for i, t in titles.items()}, {id2row[i]: v[1] for i, v in views.items()},
                  load_pairs(f"{raw}/MicroLens-50k_pairs.tsv"), TextCache(lambda x: encode_text(x).to(device)))


def make_split(inputs: Inputs, cfg, seed: int) -> Split:
    warm, val, test = split_items(inputs.ids, cfg["cold_frac"], seed)
    warm_rows, val_rows, test_rows = (torch.tensor(sorted(inputs.id2row[i] for i in s)) for s in (warm, val, test))
    pools = tag_pools(inputs.titles_by_row, warm_rows.tolist())
    assert all(pools.values()), f"empty spam tag pool: { {k: len(v) for k, v in pools.items()} }"
    prototype = make_prototype(inputs.feats, warm_rows.tolist(), inputs.views_by_row)
    return Split(seed, warm, val, test, warm_rows, val_rows, test_rows, pools, prototype)


def check_text_cache(inputs: Inputs, n: int = 200, seed: int = 0) -> tuple[float, float, int]:
    """(max abs difference, min cosine, sample size) between stored text features and a fresh encoding of the
    raw titles of a random sample of items. Blank titles cannot be encoded and are never sampled."""
    rows = [r for r in sorted(inputs.titles_by_row) if inputs.titles_by_row[r].strip()]
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    fresh = inputs.text_cache([inputs.titles_by_row[r] for r in rows])
    stored = inputs.feats["text"][rows].to(fresh)
    return ((fresh - stored).abs().max().item(), F.cosine_similarity(fresh, stored, dim=1).min().item(), len(rows))
