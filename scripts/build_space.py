"""Assemble space/ for Hugging Face: app code, requirements, the demo state (split 0, training seed 0) and
the covers it shows. Replaces its own files in space/ and deletes nothing else. Nothing is uploaded.
Usage: python scripts/build_space.py [--config configs/guard.yaml] [--frames DIR]
Needs guard_frozen.yaml (next to the config), the models saved by tune.py --version 1 and gallery_gap.json."""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crossmodal_guard.config import load_config
from crossmodal_guard.data import clip_encoders, encode_in_batches, pool_frames
from crossmodal_guard.experiment import load_inputs, make_split
from crossmodal_guard.gallery import SPLIT_SEED, load_fusion
from crossmodal_guard.guard import GuardParams
from crossmodal_guard.space import Sizes, build_state, check_bundle, cover_keys, write_bundle
from scripts.extract_features import frame_paths

FRAMES = "data/frames_raw/MicroLens-50k_frames_interval_1_number_5"


def frame_encoder(inputs, directory: str, device: str):
    """ids -> {id: [F, d]} unit embeddings of each video's frames; a video without frames gets its cover. Prints how
    far the pooled result is from the cached frame features, which the recommender was trained on."""
    def encode(ids):
        encode_images = clip_encoders(device)[1]
        paths = frame_paths(directory, ids)
        if not any(paths.values()):
            raise FileNotFoundError(f"no frames of the ready items under {directory}")
        out, cosines = {}, []
        for i in ids:
            row = inputs.id2row[i]
            if not paths[i]:
                out[i] = inputs.feats["cover"][row:row + 1]
                continue
            out[i] = encode_in_batches([Image.open(p).convert("RGB") for p in paths[i]], encode_images)
            cosines.append(F.cosine_similarity(pool_frames(list(out[i])), inputs.feats["frames"][row].cpu(), dim=0))
        print(f"ready items: {len(ids)}, without frames: {len(ids) - len(cosines)}, "
              f"min cosine to cached pooled frames: {min(cosines).item():.5f}")
        return out

    return encode


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    ap.add_argument("--frames", default=FRAMES)
    a = ap.parse_args(argv)
    config = Path(a.config)
    cfg = load_config(config)
    frozen = yaml.safe_load((config.parent / "guard_frozen.yaml").read_text())
    raw, results = cfg["paths"]["raw"], Path(cfg["paths"]["results"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = load_inputs(cfg, device)
    split = make_split(inputs, cfg, SPLIT_SEED)
    model = load_fusion(results / "models", SPLIT_SEED, 0, cfg, inputs.feats["text"].shape[1])
    sizes = Sizes()
    state, showcase = build_state(inputs, split, model, GuardParams(**frozen["guard"]), frozen["template"],
                                  frame_encoder(inputs, a.frames, device), sizes)
    with zipfile.ZipFile(f"{raw}/MicroLens-50k_covers.zip") as z:
        covers = {name: z.read(f"MicroLens-50k_covers/{item}.jpg") for name, item in
                  cover_keys(state, showcase).items()}
    out = ROOT / "space"
    write_bundle(state, out, covers, ROOT / "crossmodal_guard", results)
    warm_titles = [inputs.titles_by_row[r] for r in split.warm_rows.tolist()]
    print(json.dumps(check_bundle(out, warm_titles, sizes.items + sizes.showcase), indent=2))


if __name__ == "__main__":
    main()
