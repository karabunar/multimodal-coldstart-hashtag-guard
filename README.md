# Crossmodal Guard

Cold-start multimodal short-video recommendation (MicroLens-50k) under text corruption, and a hashtag-level guard layer
in front of a content-based recommender, with a Gradio demo.

The submitted version is git tag `v1` (`git checkout v1`).

- [Demo recording](docs/demo/demo_recording.mp4): one minute, a case that works and a case that fails
- [Presentation](docs/slides/presentation.html): one HTML file, download it and open it in a browser
- [AI usage statement](docs/ai_usage.pdf)

## Quick example (no dataset, no download)
Python 3.13.9; exact package versions are in `requirements.txt`.
```bash
pip install -r requirements.txt
python scripts/example.py   # keep, clean and repair on a toy video, a few seconds on CPU
```

## Guard layer
One script tunes and one confirms, for all three versions (`scripts/tune.py`, `scripts/confirm.py`, `--version 1|2|3`).
The results were produced with one script per version; that code is at git tag `experiments-as-run`, and the hashes and
file names in the run records refer to it.

Raw data goes in `data/`; frames are expected under `data/frames_raw/MicroLens-50k_frames_interval_1_number_5`.
Run in this order (all use `configs/guard.yaml`):

```bash
pip install -r requirements.txt
python scripts/extract_features.py --config configs/guard.yaml --frames data/frames_raw/MicroLens-50k_frames_interval_1_number_5   # CLIP features -> cache/
python scripts/check_tag_auroc.py --config configs/guard.yaml   # gate -> results/guard/tag_gate.json
python scripts/tune.py --version 1                               # split 0 cold-val -> models, grids, configs/guard_frozen.yaml
python scripts/confirm.py --version 1                            # splits 1 and 2, run once -> results/guard/confirm/
python scripts/gallery_gap.py --config configs/guard.yaml       # split 0 cold-val -> results/guard/gallery_gap.json
python scripts/build_space.py --config configs/guard.yaml       # -> space/ (uploads nothing)
cd space && CUDA_VISIBLE_DEVICES="" python app.py               # run the demo locally (needs ffmpeg)
```

`build_space.py` copies the confirmation verdict (and the exposure table `visibility.csv`) into the demo if it exists;
without it the demo says that results are pending.

**Results.** The pre-registered one-shot confirmation has been run. Of the seven criteria only C4 and C5
are met on both splits, as required; C1, C2, C3, C6 and C7 are not (C2 and C7 hold on split 1 only). `results/` is not
in the repository (gitignored); the verdict is archived as
`docs/results/guard_verdict.json` and the results, negative ones included, are summarised in
`docs/results/guard_results.md`. One deviation from the protocol, made
before any test run: titles left empty by `drop_all_tags` or `blocklist` take the guard's fallback instead of no text,
which strengthens these competitors.

**Do not rerun `tune.py --version 1` or `confirm.py --version 1`.** Both belong to a run that is done. The former overwrites
`configs/guard_frozen.yaml` and the split-0 models in `results/guard/models/` (which `gallery_gap.py` and
`build_space.py` read); the latter refuses while `results/guard/confirm/verdict.json` exists and must not be
made to run again. The commands above document how the results were produced.

## Guard layer, second version
Built after the verdict above to lose less on clean data (`crossmodal_guard/soft_guard.py`, frozen in
`configs/soft_guard_frozen.yaml`). Run order; it reads the split-0 models of the first version:

```bash
python scripts/tune.py --version 2                  # splits 0, 5, 6 cold-val -> results/guard_v2/tune/
python scripts/confirm.py --version 2 --transfer    # splits 5 and 6 cold-test, run once; not a confirmation
python scripts/confirm.py --version 2               # splits 3 and 4 cold-test, run once -> results/guard_v2/confirm/
```

**Results**. Of nine criteria C5, C8 and C9 are met (less exposure of attacked items; better than the first
version on clean data and on the mean of the four corrupted conditions). C1-C4, C6 and C7 are not: on clean data the
second version still loses 8.5% and 8.0% NDCG@20 against no guard. Verdict and tables: `docs/results/guard_v2_*`. **Do not rerun these three commands**; the two one-time ones refuse.

## Guard layer, third version
The second version's class with a stricter tuning rule: the clean loss of both recommenders, R1 and R2, is limited on
every tuning split (`crossmodal_guard/tuning_strict.py`, frozen in `configs/strict_guard_frozen.yaml`). It reads the saved models of the first two versions:

```bash
python scripts/diag_val_test_gap.py   # splits 0, 5, 6, clean val vs test -> results/guard_v2/diag/ (post hoc)
python scripts/tune.py --version 3    # splits 0, 5, 6, 7, 8 cold-val -> results/guard_v3/tune/ (about 4.5 hours)
python scripts/confirm.py --version 3 # splits 9 and 10 cold-test, run once -> results/guard_v3/confirm/ (about 1 hour)
```

**Results**. V1, V2, V4 and V5 are met, V3 is not: clean data is kept (0.0% and -0.3% for R1), but the layer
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
**Getting it.** Download MicroLens-50k from the links of the dataset authors
(<https://github.com/westlake-repl/MicroLens>, download site <https://recsys.westlake.edu.cn/>) and put it under `data/`:
```
data/MicroLens-50k_pairs.tsv                  # interactions, one user per line
data/MicroLens-50k_titles.csv                 # titles with hashtags
data/MicroLens-50k_likes_and_views.txt        # view counts (popular videos for the simulated clickbait)
data/MicroLens-50k_covers.zip                 # cover images, about 0.6 GB
data/frames_raw/MicroLens-50k_frames_interval_1_number_5/<id>-<1..5>.jpg   # five frames per video, about 18 GB
```
The videos themselves and the audio are not needed.

**Terms.** MicroLens (Westlake University) is used for academic research only and its files are not redistributed here;
the demo recording and the presentation show a few covers and titles as examples. The demo bundle holds a 2,000-video gallery (embeddings and hashtags; none where they would spell out a training title), 500
covers, 200 held-out videos as ready items with their titles, anonymous user embeddings and the trained recommender; no
training titles and no videos. Check the MicroLens terms of use before publishing it.

## Resources and limits of reproducibility
- The quick example and the tests run on CPU. Feature extraction, tuning and confirmation were run on one NVIDIA RTX
  A4000; extracted features take about 0.1 GB (`cache/`).
- The encoder is `openai/clip-vit-base-patch32`, downloaded from Hugging Face on first use. Its revision is not pinned,
  so a change on the model hub would change the features.
- Splits and training seeds are fixed in `configs/` and in the scripts, and package versions in `requirements.txt`. GPU
  training is not bit-for-bit deterministic, so numbers from a rerun can differ slightly from `docs/results/`.
