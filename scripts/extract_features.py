"""Cache CLIP features. Usage: python scripts/extract_features.py [--frames DIR]
Writes cache/{text,cover,frames}.pt and cache/ids.json (frames only if --frames is given)."""
import argparse
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microlens_robustness.config import load_config
from microlens_robustness.data.features import clip_encoders, encode_in_batches, pool_frames, save_feats
from microlens_robustness.data.loaders import build_index, load_titles


def cover_images(zf, ids, bs):
    pool = ThreadPoolExecutor(8)
    load = lambda i: Image.open(io.BytesIO(zf.read(f"MicroLens-50k_covers/{i}.jpg"))).convert("RGB")
    for s in range(0, len(ids), bs):
        yield list(pool.map(load, ids[s:s + bs]))


def frame_paths(frames_dir, ids):
    """item id -> sorted frame files. ADAPT to the real archive layout (see plan Task 4 step 4)."""
    root = Path(frames_dir)
    return {i: sorted(p for p in (root / str(i)).glob("*") if p.suffix.lower() in {".jpg", ".png"}) for i in ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--frames")
    a = ap.parse_args()
    cfg = load_config(a.config)
    raw, cache = cfg["paths"]["raw"], cfg["paths"]["cache"]
    titles = load_titles(f"{raw}/MicroLens-50k_titles.csv")
    ids, _ = build_index(titles)
    enc_text, enc_img = clip_encoders()
    feats, t0 = {}, time.time()
    feats["text"] = encode_in_batches([titles[i] for i in ids], enc_text)
    print(f"text {time.time() - t0:.0f}s", flush=True)
    zf = zipfile.ZipFile(f"{raw}/MicroLens-50k_covers.zip")
    feats["cover"] = torch.cat([enc_img(b) for b in cover_images(zf, ids, 256)])
    feats["cover"] = torch.nn.functional.normalize(feats["cover"], dim=1)
    print(f"cover {time.time() - t0:.0f}s", flush=True)
    if a.frames:
        rows = []
        for i, paths in frame_paths(a.frames, ids).items():
            e = torch.nn.functional.normalize(enc_img([Image.open(p).convert("RGB") for p in paths]), dim=1) if paths else []
            rows.append(pool_frames(list(e)))
        feats["frames"] = torch.stack(rows)
        print(f"frames {time.time() - t0:.0f}s", flush=True)
    if not a.frames:
        (Path(cache) / "frames.pt").unlink(missing_ok=True)  # never leave a stale frames cache behind
    save_feats(feats, ids, cache)


if __name__ == "__main__":
    main()
