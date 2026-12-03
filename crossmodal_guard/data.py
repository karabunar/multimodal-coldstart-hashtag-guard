import csv
import json
import os
import random

import torch
import torch.nn.functional as F


def load_pairs(path: str) -> list[list[int]]:
    """One list of item ids per user, in file order (time order within a user)."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            _, _, items = line.partition("\t")
            out.append([int(x) for x in items.split()])
    return out


def load_titles(path: str) -> dict[int, str]:
    with open(path, newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return {int(r[0]): r[1] for r in rows}


def load_views(path: str) -> dict[int, tuple[int, int]]:
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                out[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return out


def build_index(titles: dict) -> tuple[list[int], dict[int, int]]:
    ids = sorted(titles)
    return ids, {i: r for r, i in enumerate(ids)}


def split_items(ids, cold_frac=0.2, seed=0):
    """Return (warm, cold_val, cold_test); the cold half is split evenly."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    half = int(len(ids) * cold_frac / 2)
    return set(ids[2 * half:]), set(ids[:half]), set(ids[half:2 * half])


def train_examples(histories, warm):
    """(history, positive) pairs: every prefix of a user's warm items predicts the next one."""
    out = []
    for h in histories:
        w = [i for i in h if i in warm]
        out += [(w[:k], w[k]) for k in range(1, len(w))]
    return out


def eval_examples(histories, warm, cold):
    """(warm history, cold targets) per user; users missing either side are skipped."""
    out = []
    for h in histories:
        w = [i for i in h if i in warm]
        t = {i for i in h if i in cold}
        if w and t:
            out.append((w, t))
    return out


CLIP_NAME = "openai/clip-vit-base-patch32"


def encode_in_batches(items, encode_fn, bs=256) -> torch.Tensor:
    """Apply encode_fn to chunks of `items`; rows are L2-normalised, zero rows stay zero."""
    chunks = [encode_fn(items[i:i + bs]) for i in range(0, len(items), bs)]
    return F.normalize(torch.cat(chunks), dim=1) if chunks else torch.empty(0)


def pool_frames(frame_embs, dim=512) -> torch.Tensor:
    """Mean of per-frame embeddings, re-normalised; no frames -> zero vector."""
    if not frame_embs:
        return torch.zeros(dim)
    return F.normalize(torch.stack(list(frame_embs)).mean(0), dim=0)


def clip_encoders(device="cuda"):
    """Return (encode_text, encode_images) callables backed by CLIP ViT-B/32."""
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    @torch.no_grad()
    def encode_text(texts):
        t = proc.tokenizer(list(texts), padding=True, truncation=True, max_length=77, return_tensors="pt")
        return model.get_text_features(**{k: v.to(device) for k, v in t.items()}).float().cpu()

    @torch.no_grad()
    def encode_images(images):
        px = proc.image_processor(list(images), return_tensors="pt")["pixel_values"].to(device)
        return model.get_image_features(pixel_values=px).float().cpu()

    return encode_text, encode_images


def save_feats(feats: dict, ids: list, cache_dir: str):
    os.makedirs(cache_dir, exist_ok=True)
    for k, v in feats.items():
        torch.save(v, os.path.join(cache_dir, f"{k}.pt"))
    with open(os.path.join(cache_dir, "ids.json"), "w") as f:
        json.dump(ids, f)


def load_feats(cache_dir: str):
    with open(os.path.join(cache_dir, "ids.json")) as f:
        ids = json.load(f)
    feats = {n[:-3]: torch.load(os.path.join(cache_dir, n)) for n in sorted(os.listdir(cache_dir)) if n.endswith(".pt")}
    return feats, ids
