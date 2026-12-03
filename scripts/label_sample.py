"""Draw the real-hashtag labelling sample and make one sheet per item to label from.
Usage: python scripts/label_sample.py [--config configs/guard.yaml] [--frames DIR]
Items: random cold-test items of split labels.SPLIT that have hashtags and frames. Writes docs/labels/claude.csv (every
tag of every item) and docs/labels/human.csv (a random subset), both with empty labels, unless they already exist:
an existing CSV is never overwritten. Sheets (results/guard/labels/sheets/<item>.jpg) are drawn for the items of the
claude.csv on disk. No score is computed and neither CLIP nor the guard layer is loaded, so labelling stays blind."""
import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.data import load_titles, split_items
from crossmodal_guard.labels import SPLIT, item_tags, read_marks, sample_marks, sheet, write_new

FRAMES = "data/frames_raw/MicroLens-50k_frames_interval_1_number_5"
OUT = Path("docs/labels")


def frame_files(frames_dir) -> dict[int, list[Path]]:
    """item id -> its frame files <id>-<n>.jpg in frame order, from one listing of the directory."""
    found = defaultdict(list)
    for entry in os.scandir(frames_dir):
        stem, _, ext = entry.name.rpartition(".")
        item, _, n = stem.rpartition("-")
        if ext == "jpg" and item.isdigit() and n.isdigit():
            found[int(item)].append((int(n), Path(entry.path)))
    return {i: [p for _, p in sorted(files)] for i, files in found.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    ap.add_argument("--frames", default=FRAMES)
    ap.add_argument("--n-items", type=int, default=150)
    ap.add_argument("--n-human", type=int, default=70)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    titles = load_titles(f"{cfg['paths']['raw']}/MicroLens-50k_titles.csv")
    _, _, test = split_items(sorted(titles), cfg["cold_frac"], SPLIT)  # same ids and split as experiment.make_split
    frames = frame_files(a.frames)
    eligible = sorted(i for i in test if frames.get(i))
    print(f"split {SPLIT} cold-test: {len(test)} items, {len(eligible)} with frames, "
          f"{sum(bool(item_tags(titles[i])) for i in eligible)} of those with hashtags")

    claude, human = sample_marks(titles, eligible, a.n_items, a.n_human, a.seed)
    for name, marks in (("claude.csv", claude), ("human.csv", human)):
        wrote = write_new(marks, OUT / name)
        print(f"{OUT / name}: " + (f"wrote {len(marks)} marks" if wrote else "exists, left untouched"))

    marks = read_marks(OUT / "claude.csv")
    sheets = Path(cfg["paths"]["results"]) / "labels" / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for item in dict.fromkeys(marks.item):
        images = [Image.open(p) for p in frames.get(item, [])]
        sheet(images, item, titles[item], item_tags(titles[item])).save(sheets / f"{item}.jpg", quality=90)
    print(f"{marks.item.nunique()} sheets, {len(marks)} marks -> {sheets}")


if __name__ == "__main__":
    main()
