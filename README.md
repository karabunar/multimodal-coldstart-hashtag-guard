# Crossmodal Guard

Cold-start multimodal short-video recommendation (MicroLens-50k) under text corruption, and a hashtag-level guard layer
in front of a content-based recommender, with a Gradio demo.

## Quick example (no dataset, no download)
Python 3.13.9; exact package versions are in `requirements.txt`.
```bash
pip install -r requirements.txt
python scripts/example.py   # keep, clean and repair on a toy video, a few seconds on CPU
```

## Guard layer
Raw data goes in `data/`; frames are expected under `data/frames_raw/MicroLens-50k_frames_interval_1_number_5`.
Run in this order (all use `configs/guard.yaml`):

```bash
pip install -r requirements.txt
python scripts/extract_features.py --config configs/guard.yaml --frames data/frames_raw/MicroLens-50k_frames_interval_1_number_5   # CLIP features -> cache/
python scripts/check_tag_auroc.py --config configs/guard.yaml   # gate -> results/guard/tag_gate.json
python scripts/tune_guard.py --config configs/guard.yaml        # split 0 cold-val -> models, grids, configs/guard_frozen.yaml
python scripts/confirm_guard.py --config configs/guard.yaml     # splits 1 and 2, run once -> results/guard/confirm/
python scripts/gallery_gap.py --config configs/guard.yaml       # split 0 cold-val -> results/guard/gallery_gap.json
python scripts/build_space.py --config configs/guard.yaml       # -> space/ (uploads nothing)
cd space && CUDA_VISIBLE_DEVICES="" python app.py               # run the demo locally (needs ffmpeg)
```

`build_space.py` copies the confirmation verdict (and the exposure table `visibility.csv`) into the demo if it exists;
without it the demo says that results are pending.

**Results.** The pre-registered one-shot confirmation has been run (2026-12-03). Of the seven criteria only C4 and C5
are met on both splits, as required; C1, C2, C3, C6 and C7 are not (C2 and C7 hold on split 1 only). `results/` is not
in the repository (gitignored); the verdict is archived as
`docs/results/guard_verdict.json` and the results, negative ones included, are summarised in
`docs/results/guard_results.md`. Deviations from the protocol: `docs/guard_deviations.md`.

**Do not rerun `tune_guard.py` or `confirm_guard.py`.** Both belong to a run that is done. `tune_guard.py` overwrites
`configs/guard_frozen.yaml` and the split-0 models in `results/guard/models/` (which `gallery_gap.py` and
`build_space.py` read); `confirm_guard.py` refuses while `results/guard/confirm/verdict.json` exists and must not be
made to run again. The commands above document how the results were produced.

## Guard layer, second version
Built after the verdict above to lose less on clean data (`crossmodal_guard/guard_v2.py`, frozen in
`configs/guard_v2_frozen.yaml`). Run order; it reads the split-0 models of the first version:

```bash
python scripts/tune_guard_v2.py        # splits 0, 5, 6 cold-val -> results/guard_v2/tune/
python scripts/check_transfer_v2.py    # splits 5 and 6 cold-test, run once; not a confirmation
python scripts/confirm_guard_v2.py     # splits 3 and 4 cold-test, run once -> results/guard_v2/confirm/
```

**Results** (2026-12-05). Of nine criteria C5, C8 and C9 are met (less exposure of attacked items; better than the first
version on clean data and on the mean of the four corrupted conditions). C1-C4, C6 and C7 are not: on clean data the
second version still loses 8.5% and 8.0% NDCG@20 against no guard. Verdict and tables: `docs/results/guard_v2_*`. **Do not rerun the three scripts**; the two one-time ones refuse.

## Guard layer, third version
The second version's class with a stricter tuning rule: the clean loss of both recommenders, R1 and R2, is limited on
every tuning split (`crossmodal_guard/tuning_v3.py`, frozen in `configs/guard_v3_frozen.yaml`). It reads the saved models of the first two versions:

```bash
python scripts/diag_val_test_gap.py   # splits 0, 5, 6, clean val vs test -> results/guard_v2/diag/ (post hoc)
python scripts/tune_guard_v3.py       # splits 0, 5, 6, 7, 8 cold-val -> results/guard_v3/tune/ (about 4.5 hours)
python scripts/confirm_guard_v3.py    # splits 9 and 10 cold-test, run once -> results/guard_v3/confirm/ (about 1 hour)
```

**Results** (2026-12-10). V1, V2, V4 and V5 are met, V3 is not: clean data is kept (0.0% and -0.3% for R1), but the layer
barely intervenes and no longer helps under clickbait. Verdict and tables: `docs/results/guard_v3_*`,
`docs/results/val_test_gap.csv`. **Do not rerun the tuning or the confirmation**; the latter refuses.

## Other title scores and other encoders (post hoc)
Cold-validation items only, no recommender -> `docs/results/posthoc_title_scores.csv`. SigLIP needs `sentencepiece`
(not in `requirements.txt`; no other script uses it). Models are downloaded on first use (SigLIP-base about 0.8 GB,
LAION ViT-L/14 about 1.7 GB). Extraction takes about 30 minutes on a GPU.
```bash
python scripts/posthoc_title_scores.py --extract siglip cache/siglip
python scripts/posthoc_title_scores.py --extract laion-l14 cache/laion-l14
python scripts/posthoc_title_scores.py --features siglip=cache/siglip --features laion-l14=cache/laion-l14
```

## Post hoc comparisons and figures
Needs the saved per-user results of both confirmation runs under `results/`; changes no verdict.
```bash
python scripts/posthoc_vision.py      # -> docs/results/posthoc_vision.csv
python scripts/make_figures.py en     # -> docs/figures/en/*.png
```

## Saved results
`docs/results/` holds the verdicts and the aggregate tables of both confirmation runs, so the reported numbers can be
checked without `results/`: `guard_v1_{metrics,actions,detection,visibility,profile}.csv`, `guard_v2_*`, and the post
hoc `posthoc_vision.csv`. The full evaluation needs MicroLens-50k and a GPU (about 2 hours per confirmation run).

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
