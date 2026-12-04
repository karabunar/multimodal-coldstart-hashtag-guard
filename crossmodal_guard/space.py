"""Assembles the Hugging Face Space and checks what it ships.

From the warm (training) videos only these leave the machine: the gallery's visual and text embeddings and hashtags,
and the covers of the showcase videos. Never their titles or videos. Ready items are cold-test videos."""
import json
import random
import shutil
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch

from .demo import DemoState, save_state
from .experiment import Inputs, Split
from .gallery import GALLERY_SIZE, sample_gallery
from .guard import Guard, GuardParams
from .model import Recommender, user_matrix
from .tags import join_title, parse_title, tag_key

SEED = 0


@dataclass(frozen=True)
class Sizes:
    gallery: int = GALLERY_SIZE
    showcase: int = 300
    items: int = 200
    users: int = 500


APP = ("from pathlib import Path\n\nfrom crossmodal_guard.demo import main\n\n"
       "main(Path(__file__).resolve().parent)  # this file's directory, wherever the app is started from\n")
REQUIREMENTS = ("torch\ntransformers\nhuggingface-hub<1.0\ngradio<6\nscikit-learn\npsutil\npandas\npyyaml\nnumpy\n"
                "pillow\n")
PACKAGES = "ffmpeg\n"
README = """---
title: Hashtag guard for video recommenders
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
---
A layer in front of a content-based cold-start recommender: it checks every hashtag of a new video against its frames,
removes those that do not match, and replaces a title that still does not match. Upload a video or pick a ready item,
edit the title, and see the decision and whose feed the video would land in. What was and was not measured is listed
at the bottom of the app.

## Data in this Space
Data: MicroLens-50k (Westlake University), **for academic research only**. This is a research project, not a
redistribution of the dataset, and the dataset is not offered for download here. Included:

- a gallery of about 2,000 training videos: CLIP visual and text embeddings and hashtags only (no hashtags for a
  video where they would spell out a training title);
- covers of the 300 most watched training videos, shown in the before/after galleries;
- 200 held-out (cold-test) videos as ready items: title, cover and CLIP frame embeddings;
- 500 anonymous user embeddings, each with the showcase videos in that history, and the trained recommender.
- aggregate result tables: the confirmation verdict (`verdict.json`), the attacked videos' share of top-20 lists
  (`visibility.csv`) and the gallery gap (`gallery_gap.json`).

No training titles and no training videos are included. No video file is included.
"""
FILES = ("app.py", "README.md", "requirements.txt", "packages.txt", "state.pt")
RESULTS = {"gallery_gap.json": "gallery_gap.json", "verdict.json": "confirm/verdict.json",
           "visibility.csv": "confirm/visibility.csv"}  # in space: in results
LOCAL = ("__pycache__", ".gradio")  # left behind by running the app in place
MANAGED = (*FILES, *RESULTS, "covers", "crossmodal_guard", *LOCAL)  # all that a rebuild may delete
STATE_KEYS = {"guard", "model", "users", "user_histories", "showcase_size", "gallery_visual", "gallery_tags", "items"}


def gallery_hashtags(titles: list[str], warm_titles: list[str]) -> list[tuple[str, ...]]:
    """The hashtags shipped for each gallery title: none if they would give a warm title away, which is so for a title
    whose body text has no letters or digits and for hashtags that together are some other warm title."""
    spelled = _title_keys(warm_titles)
    parsed = (parse_title(t) for t in titles)
    return [p.tags if any(map(str.isalnum, p.body)) and not _spells(p.tags, spelled) else () for p in parsed]


def _title_keys(titles) -> set[str]:
    return {tag_key(t) for t in titles if t.strip()}


def _spells(tags, title_keys: set[str]) -> bool:
    """Whether the hashtags, written as a title, are one of the titles (ignoring case and spacing)."""
    return bool(tags) and tag_key(join_title("", tags)) in title_keys


def most_seen(histories, warm: set, n: int) -> list[int]:
    """The `n` warm items with the most interactions (ties: lower id)."""
    counts = Counter(i for h in histories for i in h if i in warm)
    return sorted(counts, key=lambda i: (-counts[i], i))[:n]


@torch.no_grad()
def build_state(inputs: Inputs, split: Split, model: Recommender, params: GuardParams, template: str, ready_frames,
                sizes: Sizes = Sizes()) -> tuple[DemoState, list[int]]:
    """(demo state, item ids of the showcase rows, in id order). The guard is calibrated on all warm items and then
    searches the gallery only. Ready items are drawn from the cold-test items of `split`; `ready_frames` maps their ids
    to {id: [F, d]} frame embeddings. Users are drawn among those who watched a showcase video; their embedding comes
    from their whole warm history, of which only the showcase part is kept."""
    guard = Guard.calibrate(params, inputs.feats, split.warm_rows, inputs.titles_by_row, inputs.text_cache, template)
    gallery = sample_gallery(split.warm_rows, sizes.gallery)
    pool = guard.with_pool(inputs.feats, gallery)
    cpu = lambda t: t.detach().cpu().clone()
    small = Guard(params, cpu(pool.mu), pool.tag_tau, pool.title_tau, torch.empty(0), cpu(pool.pool_visual),
                  cpu(pool.pool_text), inputs.text_cache, template)

    # by id: a row number, and so a cover name, must not tell a popularity rank (a seeded shuffle could be undone)
    showcase = sorted(most_seen(inputs.histories, split.warm, sizes.showcase))
    row_of = {item: row for row, item in enumerate(showcase)}
    warm_histories = ([i for i in h if i in split.warm] for h in inputs.histories)
    eligible = [h for h in warm_histories if any(i in row_of for i in h)]
    chosen = random.Random(SEED).sample(eligible, min(sizes.users, len(eligible)))
    model = deepcopy(model).to(inputs.feats["text"].device).eval()
    users = cpu(user_matrix(model, inputs.feats, inputs.id2row, chosen))

    ready = random.Random(SEED).sample(sorted(split.test), sizes.items)
    frames = ready_frames(ready)
    items = {i: {"title": inputs.titles_by_row[inputs.id2row[i]], "frames": cpu(frames[i])} for i in ready}
    titles_of = lambda rows: [inputs.titles_by_row[r] for r in rows.tolist()]
    state = DemoState(guard=small, model=model.cpu(), users=users,
                      user_histories=[list(dict.fromkeys(row_of[i] for i in h if i in row_of)) for h in chosen],
                      showcase_size=len(showcase), gallery_visual=small.pool_visual,
                      gallery_tags=gallery_hashtags(titles_of(gallery), titles_of(split.warm_rows)), items=items)
    return state, showcase


def cover_keys(state: DemoState, showcase: list[int]) -> dict[str, int]:
    """Cover file name (without .jpg) -> item id: the ready items and the showcase rows."""
    return {**{f"item_{i}": i for i in state.items}, **{f"showcase_{r}": i for r, i in enumerate(showcase)}}


def write_bundle(state: DemoState, out, covers: dict[str, bytes], package, results) -> None:
    """Write the Space into `out`: app files, state.pt, covers (name -> JPEG bytes), the sources of `package` and,
    from `results`, gallery_gap.json and (where they exist) confirm/verdict.json and confirm/visibility.csv. Only the
    entries named in MANAGED are replaced; nothing else in or outside `out` is deleted."""
    out, results = Path(out), Path(results)
    if out.is_symlink():
        raise ValueError(f"{out} is a symlink: refusing to write the Space through it")
    json.loads((results / RESULTS["gallery_gap.json"]).read_text())  # required: fail before anything is removed
    out.mkdir(parents=True, exist_ok=True)
    for entry in (out / name for name in MANAGED):
        if entry.is_symlink() or entry.is_file():
            entry.unlink()
        elif entry.is_dir():
            shutil.rmtree(entry)
    (out / "app.py").write_text(APP)
    (out / "README.md").write_text(README)
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "packages.txt").write_text(PACKAGES)
    save_state(state, out / "state.pt")
    (out / "covers").mkdir()
    for name, content in covers.items():
        (out / "covers" / f"{name}.jpg").write_bytes(content)
    (out / "crossmodal_guard").mkdir()
    for source in sorted(Path(package).glob("*.py")):
        shutil.copyfile(source, out / "crossmodal_guard" / source.name)
    for name, source in RESULTS.items():
        if (results / source).is_file():
            shutil.copyfile(results / source, out / name)


def check_bundle(out, warm_titles: list[str], max_covers: int) -> dict:
    """Read the written Space back and raise ValueError if it holds a file or a state entry it should not, more than
    `max_covers` covers or other covers than the demo shows, a warm title anywhere but among the ready items, or a
    gallery video whose hashtags spell out a warm title (a single hashtag that equals a whole title written without
    '#' is counted, not rejected). Returns a summary."""
    out = Path(out)
    files = [p for p in sorted(out.rglob("*")) if p.is_file()
             and not set(p.relative_to(out).parts) & {*LOCAL, ".git"}]
    unexpected = [str(p.relative_to(out)) for p in files if not _expected(p.relative_to(out))]
    if unexpected:
        raise ValueError(f"unexpected files in the Space: {unexpected[:10]}")
    d = torch.load(out / "state.pt", map_location="cpu", weights_only=True)
    if set(d) != STATE_KEYS:
        raise ValueError(f"unexpected keys in state.pt: {sorted(set(d) ^ STATE_KEYS)}")

    shown = {f"item_{k}.jpg" for k in d["items"]} | {f"showcase_{r}.jpg" for r in range(d["showcase_size"])}
    covers = {p.name for p in files if p.parent.name == "covers"}
    if covers != shown or len(covers) > max_covers:
        raise ValueError(f"wrong covers: {len(covers)} files (at most {max_covers}), "
                         f"{len(covers - shown)} not shown by the demo, {len(shown - covers)} missing")

    warm = {t.strip() for t in warm_titles if t.strip()}
    spelled = _title_keys(warm)
    rebuilt = sum(_spells(tags, spelled) for tags in d["gallery_tags"])
    if rebuilt:
        raise ValueError(f"the hashtags of {rebuilt} gallery video(s) spell out a warm title")
    ready = [item["title"].strip() for item in d["items"].values()]
    rest = {k: v for k, v in d.items() if k not in ("items", "gallery_tags")}
    rest["items"] = [{k: v for k, v in item.items() if k != "title"} for item in d["items"].values()]
    leaked = [s for s in _strings(rest) if s.strip() in warm]
    long = [t for t in warm if len(t) >= 30]  # shorter ones can occur in code by chance
    for p in files:
        if p.suffix in (".py", ".md", ".txt", ".json", ".csv"):
            text = p.read_text()
            leaked += [t for t in long if t in text]
    if leaked:
        raise ValueError(f"the Space holds {len(leaked)} warm title string(s) outside the ready items")
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files), "covers": len(covers),
            "items": len(d["items"]), "gallery": len(d["gallery_tags"]), "showcase": d["showcase_size"],
            "users": len(d["users"]), "verdict": (out / "verdict.json").is_file(),
            "visibility": (out / "visibility.csv").is_file(),
            "gallery_with_hashtags": sum(map(bool, d["gallery_tags"])),
            "gallery_hashtags": sum(map(len, d["gallery_tags"])),
            "ready_titles_also_warm": sum(t in warm for t in ready),
            "gallery_tags_equal_to_a_warm_title": sum(tag.strip() in warm for tags in d["gallery_tags"]
                                                      for tag in tags)}


def _expected(path: Path) -> bool:
    if len(path.parts) == 1:
        return path.name in (*FILES, *RESULTS)
    folder = {"covers": ".jpg", "crossmodal_guard": ".py"}.get(path.parts[0])
    return len(path.parts) == 2 and path.suffix == folder


def _strings(value):
    """Every string in a loaded state, dictionary keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)
