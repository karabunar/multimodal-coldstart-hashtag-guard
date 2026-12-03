# Crossmodal Guard

Cold-start multimodal short-video recommendation (MicroLens-50k) under text corruption, and a hashtag-level guard layer
in front of a content-based recommender, with a Gradio demo.

## Guard layer
Raw data goes in `data/`; frames are expected under `data/frames_raw/MicroLens-50k_frames_interval_1_number_5`.
Run in this order (all use `configs/guard.yaml`):

```bash
pip install -r requirements.txt
python scripts/extract_features.py --config configs/guard.yaml --frames data/frames_raw/MicroLens-50k_frames_interval_1_number_5   # CLIP features -> cache/
python scripts/check_tag_auroc.py --config configs/guard.yaml   # gate -> results/guard/tag_gate.json
python scripts/tune_guard.py --config configs/guard.yaml        # split 0 cold-val -> models, grids, configs/guard_frozen.yaml
python scripts/confirm_guard.py --config configs/guard.yaml     # splits 1 and 2, run once -> results/guard/confirm/ (not in the repository yet)
python scripts/gallery_gap.py --config configs/guard.yaml       # split 0 cold-val -> results/guard/gallery_gap.json
python scripts/build_space.py --config configs/guard.yaml       # -> space/ (uploads nothing)
cd space && CUDA_VISIBLE_DEVICES="" python app.py               # run the demo locally (needs ffmpeg)
```

`build_space.py` copies the confirmation verdict into the demo if it exists; without it the demo says that results are
pending.

## Earlier experiments (alignment defense)
```bash
python scripts/run_experiments.py --config configs/final.yaml   # -> results/final/*.csv, verdict.json
python scripts/make_report.py results/final                     # -> results/final/report.md
```

## Tests
```bash
pytest --cov=crossmodal_guard --cov-fail-under=80
```

## Data
MicroLens (Westlake University) is used for academic research only and is not redistributed here. The demo bundle holds
a 2,000-video gallery (embeddings and hashtags; none where they would spell out a training
title), 500 covers, 200 held-out videos as ready items with their titles,
anonymous user embeddings and the trained recommender; no training titles and no videos. Check the MicroLens terms of use
before publishing it. Audio is not used.
