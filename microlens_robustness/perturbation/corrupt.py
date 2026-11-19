import re
from collections import Counter

import torch
import torch.nn.functional as F


def _choose(rows: torch.Tensor, rho: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = round(rho * len(rows))
    return rows[torch.randperm(len(rows), generator=g)[:n]]


def _mask(n_items: int, chosen: torch.Tensor) -> torch.Tensor:
    m = torch.zeros(n_items, dtype=torch.bool)
    m[chosen] = True
    return m


def _copy(feats):
    return {k: v.clone() for k, v in feats.items()}


def popular_tags(titles_by_row: dict, warm_rows, top=50) -> list[str]:
    """Most frequent hashtags (text after '#') among warm titles."""
    c = Counter(t.strip() for r in warm_rows for t in re.findall(r"#\s*([^#]+)", titles_by_row[r]))
    return [t for t, _ in c.most_common(top) if t]


def make_prototype(feats, warm_rows, views_by_row: dict, top=100) -> torch.Tensor:
    best = sorted(warm_rows, key=lambda r: views_by_row[r], reverse=True)[:top]
    return F.normalize(feats["text"][best].mean(0), dim=0)


def hashtag_spam(feats, rows, titles_by_row, tags, encode_text, rho, seed, k=5):
    out, chosen = _copy(feats), _choose(rows, rho, seed)
    if len(chosen):
        g = torch.Generator().manual_seed(seed + 1)
        spam = []
        for r in chosen.tolist():
            pick = torch.randperm(len(tags), generator=g)[:k].tolist()
            spam.append(titles_by_row[r] + " " + " ".join(f"# {tags[i]}" for i in pick))
        out["text"][chosen] = F.normalize(encode_text(spam), dim=1).to(out["text"].dtype)
    return out, _mask(len(feats["text"]), chosen)


def clickbait(feats, rows, prototype, rho, seed):
    out, chosen = _copy(feats), _choose(rows, rho, seed)
    out["text"][chosen] = prototype.to(out["text"].dtype)
    return out, _mask(len(feats["text"]), chosen)


def random_swap(feats, rows, rho, seed):
    out, chosen = _copy(feats), _choose(rows, rho, seed)
    g = torch.Generator().manual_seed(seed + 2)
    pos = {r: i for i, r in enumerate(rows.tolist())}
    for r in chosen.tolist():
        donor = rows[(pos[r] + 1 + torch.randint(len(rows) - 1, (1,), generator=g).item()) % len(rows)]
        out["text"][r] = feats["text"][donor]
    return out, _mask(len(feats["text"]), chosen)


def drop_modality(feats, rows, modality, rho, seed):
    out, chosen = _copy(feats), _choose(rows, rho, seed)
    out[modality][chosen] = 0
    return out, _mask(len(feats["text"]), chosen)
