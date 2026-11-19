import json
import os

import torch
import torch.nn.functional as F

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
