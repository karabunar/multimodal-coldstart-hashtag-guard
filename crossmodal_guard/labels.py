"""Hand-labelled real hashtags: sampling, sheets, agreement between two labellers, and tag metrics.
Nothing here imports the guard layer; score_marks only needs an object with its interface."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

from .tags import parse_title, tag_key

LABELS = ("uyumlu", "uyumsuz", "emin değil", "genel")
POSITIVE, NEGATIVE = "uyumsuz", "uyumlu"  # AUROC and precision/recall leave out "emin değil" and "genel"
SPLIT = 1  # the labelled items are cold-test items of this split seed
COLUMNS = ["item", "tag", "label"]
USABLE_KAPPA = 0.6
FRAMES = 5
# (path, face index), first found wins; face 2 of Noto Sans CJK is Simplified Chinese (some titles are Chinese)
FONTS = (("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
         ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0), ("DejaVuSans.ttf", 0))


def item_tags(title: str) -> list[str]:
    """The hashtags of a title, first spelling of each tag key (repeats count once, as in tag detection)."""
    first = {}
    for tag in parse_title(title).tags:
        first.setdefault(tag_key(tag), tag)
    return list(first.values())


def sample_marks(titles_by_row: dict, rows, n_items: int = 150, n_human: int = 70,
                 seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all marks of n_items random tagged items, n_human random marks of those), both with an empty label column.
    `rows` are keys of `titles_by_row` (item ids work as well). The subset keeps the order of the full sheet."""
    tagged = [r for r in sorted(rows) if item_tags(titles_by_row[r])]
    if len(tagged) < n_items:
        raise ValueError(f"only {len(tagged)} items have hashtags, {n_items} requested")
    rng = random.Random(seed)
    marks = [(r, t, "") for r in rng.sample(tagged, n_items) for t in item_tags(titles_by_row[r])]
    if len(marks) < n_human:
        raise ValueError(f"only {len(marks)} marks, {n_human} requested for the human subset")
    human = sorted(rng.sample(range(len(marks)), n_human))
    return pd.DataFrame(marks, columns=COLUMNS), pd.DataFrame([marks[i] for i in human], columns=COLUMNS)


def checked(labels: pd.Series) -> pd.Series:
    """Labels with surrounding whitespace removed; ValueError if any is empty or not one of LABELS."""
    labels = labels.astype(str).str.strip()
    bad = sorted(set(labels) - set(LABELS))
    if bad:
        raise ValueError(f"unknown or empty labels {bad}; allowed: {LABELS}")
    return labels


def _keyed(marks: pd.DataFrame, name: str) -> pd.Series:
    if marks.duplicated(["item", "tag"]).any():
        raise ValueError(f"{name} marks the same (item, tag) twice")
    return pd.Series(checked(marks.label).values, index=pd.MultiIndex.from_frame(marks[["item", "tag"]]))


def cohen_kappa(a, b) -> float:
    """Unweighted Cohen's kappa of two label sequences; nan when chance agreement is 1 (one category only)."""
    a, b = np.asarray(a), np.asarray(b)
    observed = float(np.mean(a == b))
    chance = sum(np.mean(a == c) * np.mean(b == c) for c in set(a) | set(b))
    return float("nan") if chance == 1 else (observed - chance) / (1 - chance)


def agreement(claude: pd.DataFrame, human: pd.DataFrame) -> dict:
    """Cohen's kappa over the human marks, each matched to the AI mark of the same (item, tag). Every label of both
    tables must be one of LABELS, and every human mark must be in `claude` (ValueError otherwise)."""
    c, h = _keyed(claude, "claude"), _keyed(human, "human")
    missing = h.index.difference(c.index)
    if len(missing):
        raise ValueError(f"{len(missing)} human marks are not in claude, e.g. {missing[0]}")
    c = c.loc[h.index]
    kappa = cohen_kappa(c.values, h.values)
    return {"kappa": kappa, "n": len(h), "observed": float(np.mean(c.values == h.values)),
            "usable": bool(kappa >= USABLE_KAPPA)}


def tag_metrics(labels: pd.Series, scores, tau: float) -> dict:
    """Detection of `uyumsuz` (positive) against `uyumlu` (negative) tags by a low score: AUROC of -score, and
    precision/recall of dropping tags with score < tau. Also label counts and the dropped share of each label."""
    labels, scores = checked(pd.Series(labels)).values, np.asarray(scores, dtype=float)
    dropped = scores < tau
    pos, neg = labels == POSITIVE, labels == NEGATIVE
    used = pos | neg
    both = pos.any() and neg.any()
    n_dropped = int((dropped & used).sum())
    return {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            "counts": {l: int((labels == l).sum()) for l in LABELS},
            "auroc": float(roc_auc_score(pos[used], -scores[used])) if both else float("nan"),
            "precision": float((dropped & pos).sum() / n_dropped) if n_dropped else float("nan"),
            "recall": float((dropped & pos).sum() / pos.sum()) if pos.any() else float("nan"),
            "drop_rate": {l: float(dropped[labels == l].mean()) if (labels == l).any() else float("nan")
                          for l in LABELS}}


def json_text(value) -> str:
    """Strict JSON for a result: nan and infinity (an undefined metric) are written as null."""
    def plain(v):
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        return v
    return json.dumps(plain(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def score_marks(guard, marks: pd.DataFrame, visual: torch.Tensor, id2row: dict) -> np.ndarray:
    """The guard's score of every (item, tag) mark: the templated tag against the item's visual embedding.
    ValueError for an item without a visual embedding (the guard cannot judge it)."""
    items, tags, scores = marks.item.to_numpy(), marks.tag.to_numpy(), np.empty(len(marks))
    for item in dict.fromkeys(items):
        v = visual[id2row[item]]
        if not v.any():
            raise ValueError(f"item {item} has no visual embedding")
        at = np.flatnonzero(items == item)
        texts = guard.text_cache([guard.template.format(t) for t in tags[at]])
        scores[at] = guard.score_text(texts, v).cpu().numpy()
    return scores


def _font(size: int):
    for path, index in FONTS:
        try:
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line] if line else lines


def sheet(frames: list, item, title: str, tags: list[str], frame_size=(300, 169), font_size: int = 22) -> Image.Image:
    """The FRAMES frames side by side (grey where a frame is missing), then the item id, the full title and the
    numbered tags below. Shows no score of any kind."""
    w, h = frame_size
    width, pad, font = FRAMES * w, 10, _font(font_size)
    scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = [f"item {item}"]
    lines += _wrap(scratch, f"title: {title}", font, width - 2 * pad)
    lines += _wrap(scratch, "tags: " + "   ".join(f"[{i}] {t}" for i, t in enumerate(tags, 1)), font, width - 2 * pad)
    line_h = font_size + 6
    img = Image.new("RGB", (width, h + 2 * pad + line_h * len(lines)), "white")
    for i in range(FRAMES):
        tile = frames[i].convert("RGB").resize((w, h)) if i < len(frames) else Image.new("RGB", (w, h), "grey")
        img.paste(tile, (i * w, 0))
    draw = ImageDraw.Draw(img)
    for n, line in enumerate(lines):
        draw.text((pad, h + pad + n * line_h), line, fill="black", font=font)
    return img


def read_marks(path) -> pd.DataFrame:
    """A marks CSV with empty labels kept as "" (not NaN)."""
    return pd.read_csv(path, dtype={"item": np.int64, "tag": str, "label": str}, keep_default_na=False)[COLUMNS]


def write_new(marks: pd.DataFrame, path) -> bool:
    """Write `marks` as CSV unless `path` already exists; True if written. An existing file is never touched."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", newline="", encoding="utf-8") as f:
            marks[COLUMNS].to_csv(f, index=False)
    except FileExistsError:
        return False
    return True
