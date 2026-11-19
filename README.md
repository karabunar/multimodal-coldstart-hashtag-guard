# MicroLens Robustness

Cold-start multimodal short-video recommendation (MicroLens-50k) with test-time text corruption,
a CLIP-alignment conflict defense, controls, and a Gradio demo.

```bash
pip install -r requirements.txt
python scripts/extract_features.py [--frames DIR]   # CLIP features -> cache/
python scripts/run_experiments.py                   # results/*.csv, verdict.json
python scripts/make_report.py                       # results/report.md
python scripts/build_space.py                       # space/ for Hugging Face
pytest --cov=microlens_robustness --cov-fail-under=80
```
Raw data goes in `data/` (see the design doc, section 3). Audio is not used in v1.
