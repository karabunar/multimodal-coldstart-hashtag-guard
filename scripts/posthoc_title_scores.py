"""Post hoc check on cold-validation items (splits 0 and 5), no recommender: can another image-text score, or SigLIP
instead of CLIP, separate wrong titles from clean ones better? Changes no verdict.
  python scripts/posthoc_title_scores.py                              score the CLIP features of cache/
  python scripts/posthoc_title_scores.py --extract MODEL DIR          write text and frame features of MODEL to DIR
  python scripts/posthoc_title_scores.py --features MODEL=DIR ...     also score those (repeatable)
MODEL is one of ENCODERS. On a GPU the encoders run in half precision, so their numbers differ slightly from a full-precision
run. SigLIP needs the sentencepiece package (and a protobuf at least as new as it asks for).
Writes docs/results/posthoc_title_scores.csv."""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from extract_features import frame_paths

from crossmodal_guard.config import load_config
from crossmodal_guard.corrupt import make_prototype
from crossmodal_guard.data import build_index, load_feats, load_titles, load_views, pool_frames, save_feats, split_items
from crossmodal_guard.defense import visual

# name -> (Hugging Face id, text padding, text length); every one is used through get_text_features and
# get_image_features
ENCODERS = {"siglip": ("google/siglip-base-patch16-224", "max_length", 64),
            "laion-l14": ("laion/CLIP-ViT-L-14-laion2B-s32B-b82K", "longest", 77)}
SPLITS = (0, 5)
K_TEXT, K_VIDEO = 10, 50


@torch.no_grad()
def grouped_frames(frames_dir: str, ids) -> dict:
    """item id -> frame files in order, from one directory listing (the files are named <id>-<n>.jpg)."""
    wanted, found = set(ids), {}
    for entry in os.scandir(frames_dir):
        stem, dot, ext = entry.name.rpartition(".")
        item, dash, number = stem.rpartition("-")
        if dot and dash and ext == "jpg" and number.isdigit() and item.isdigit() and int(item) in wanted:
            found.setdefault(int(item), []).append((int(number), entry.path))
    return {i: [p for _, p in sorted(found.get(i, []))] for i in ids}


@torch.no_grad()
def extract(name: str, raw: str, out: str, device: str, limit: int | None = None) -> None:
    """Text and mean-frame features of one encoder for all items (the first `limit` only, to try the code)."""
    from transformers import AutoModel, AutoProcessor

    hf_id, padding, length = ENCODERS[name]
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(hf_id, dtype=dtype).to(device).eval()
    proc = AutoProcessor.from_pretrained(hf_id)
    titles = load_titles(f"{raw}/MicroLens-50k_titles.csv")
    ids = build_index(titles)[0][:limit]
    unit = lambda o: F.normalize((o if torch.is_tensor(o) else o.pooler_output).float(), dim=1).cpu()
    text = []
    for s in range(0, len(ids), 256):
        batch = proc.tokenizer([titles[i] for i in ids[s:s + 256]], padding=padding, truncation=True,
                               max_length=length, return_tensors="pt")
        text.append(unit(model.get_text_features(**batch.to(device))))
    paths = grouped_frames(f"{raw}/frames_raw/MicroLens-50k_frames_interval_1_number_5", ids)
    load = lambda p: proc.image_processor(Image.open(p).convert("RGB"), return_tensors="pt")["pixel_values"][0]
    frames = []
    with ThreadPoolExecutor(12) as pool:
        for s in range(0, len(ids), 64):
            chunk = [paths[i] for i in ids[s:s + 64]]
            flat = [p for ps in chunk for p in ps]
            pixels = torch.stack(list(pool.map(load, flat))).to(device, dtype)
            embs = unit(model.get_image_features(pixel_values=pixels))
            for part in embs.split([len(ps) for ps in chunk]):
                frames.append(pool_frames(list(part), dim=embs.shape[1]))
            if (s // 64) % 50 == 0:
                print(f"frames {s}/{len(ids)}", flush=True)
    frames = torch.stack(frames)
    assert (frames.abs().sum(1) > 0).all(), "an item has no frame"
    # no covers: the zero rows are never used, as every item has frames
    save_feats({"text": torch.cat(text), "frames": frames, "cover": torch.zeros_like(frames)}, ids, out)


def score_splits(model_name: str, cache: str, cfg) -> list[dict]:
    raw = cfg["paths"]["raw"]
    feats, ids = load_feats(cache)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feats = {k: v.to(device) for k, v in feats.items()}
    _, id2row = build_index(load_titles(f"{raw}/MicroLens-50k_titles.csv"))
    views = {id2row[i]: v[1] for i, v in load_views(f"{raw}/MicroLens-50k_likes_and_views.txt").items()}
    vis, text = F.normalize(visual(feats), dim=1), F.normalize(feats["text"], dim=1)
    rows = []
    for seed in SPLITS:
        warm, val, _ = split_items(ids, cfg["cold_frac"], seed)
        w = torch.tensor(sorted(id2row[i] for i in warm))
        c = torch.tensor(sorted(id2row[i] for i in val))
        hub = vis[w].mean(0)
        neighbours = F.normalize(text[w][(vis[c] @ vis[w].T).topk(K_TEXT, 1).indices].mean(1), dim=1)
        g = torch.Generator().manual_seed(seed)
        donor = (torch.arange(len(c)) + 1 + torch.randint(len(c) - 1, (len(c),), generator=g)) % len(c)
        prototype = make_prototype(feats, w.tolist(), views).to(text)
        texts = {"clean": text[c], "clickbait": prototype.expand(len(c), -1), "swap": text[c][donor]}
        scores = {}
        for kind, t in texts.items():
            own = (t * vis[c]).sum(1)
            videos = t @ vis[w].T
            scores[kind] = {"current": own - t @ hub, "neighbour_text": (t * neighbours).sum(1),
                            "csls": own - videos.topk(K_VIDEO, 1).values.mean(1),
                            "video_rank": (videos < own[:, None]).float().mean(1)}
        ref_a, ref_b = scores["clean"]["current"], scores["clean"]["neighbour_text"]
        for s in scores.values():
            s["current_plus_neighbour"] = ((s["current"] - ref_a.mean()) / ref_a.std()
                                           + (s["neighbour_text"] - ref_b.mean()) / ref_b.std())
        for name in scores["clean"]:
            clean = scores["clean"][name].cpu().numpy()
            for bad in ("clickbait", "swap"):
                x = scores[bad][name].cpu().numpy()
                rows.append({"model": model_name, "split": seed, "score": name, "wrong": bad,
                             "auroc": roc_auc_score(np.r_[np.zeros(len(clean)), np.ones(len(x))], -np.r_[clean, x]),
                             "recall_fpr1": float(np.mean(x < np.percentile(clean, 1))),
                             "recall_fpr5": float(np.mean(x < np.percentile(clean, 5)))})
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    ap.add_argument("--extract", nargs=2, metavar=("MODEL", "DIR"))
    ap.add_argument("--features", action="append", default=[], metavar="MODEL=DIR")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, help="with --extract: only the first N items (to try the code)")
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config))
    if a.extract:
        if a.extract[0] not in ENCODERS:
            raise SystemExit(f"unknown model {a.extract[0]!r}; known: {sorted(ENCODERS)}")
        extract(a.extract[0], cfg["paths"]["raw"], a.extract[1], a.device, a.limit)
        return
    rows = score_splits("clip", cfg["paths"]["cache"], cfg)
    for spec in a.features:
        name, _, folder = spec.partition("=")
        rows += score_splits(name, folder, cfg)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "docs" / "results" / "posthoc_title_scores.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
