"""Early-stop gate: does per-hashtag CLIP scoring separate injected tags from a title's own tags?
Usage: python scripts/check_tag_auroc.py [--config configs/guard.yaml]
Uses only the cold-validation items of the tuning split. Writes tag_gate.json; exits 1 if the gate fails."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.defense import visual
from crossmodal_guard.evaluation import auroc
from crossmodal_guard.experiment import check_text_cache, corruption_seed, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams
from crossmodal_guard.scenarios import build_scenario
from crossmodal_guard.visibility import tag_detection

THRESHOLD = 0.65
TEMPLATES = ("{}", "a video about {}")  # the second is tried only if the first fails
SPAM = ("spam_popular", "spam_rare")
RHO, SEED = 0.5, corruption_seed("val", 0)  # 1000, as the gate was run
MIN_COSINE = 0.999


def template_auroc(inputs, split, template) -> dict:
    """Tag-level AUROC on cold-val under each spam condition and under both together ('combined')."""
    guard = Guard.calibrate(GuardParams(10, 10, "repair"), inputs.feats, split.warm_rows, inputs.titles_by_row,
                            inputs.text_cache, template)  # AUROC does not depend on the thresholds
    vis, found = visual(inputs.feats), {}
    for name in SPAM:
        scenario = build_scenario(name, RHO, inputs.feats, split.val_rows, inputs.titles_by_row, split.pools,
                                  split.prototype, inputs.text_cache, SEED)
        found[name] = tag_detection(guard, scenario, split.val_rows, vis)
        print(f"{template!r} {name}: {int(found[name][1].sum())} injected of {len(found[name][1])} tags")
    scores, labels = (np.concatenate(parts) for parts in zip(*found.values()))
    return {"combined": auroc(scores, labels), **{name: auroc(*pair) for name, pair in found.items()}}


def gate(inputs, split) -> dict:
    tried = {}
    for template in TEMPLATES:
        tried[template] = template_auroc(inputs, split, template)
        if tried[template]["combined"] >= THRESHOLD:
            return {"auroc": tried, "template": template, "passed": True}
    return {"auroc": tried, "template": None, "passed": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    max_abs, min_cos, n = check_text_cache(inputs)
    print(f"stored vs re-encoded text features, {n} items: max abs diff {max_abs:.3g}, min cosine {min_cos:.6f}")
    if min_cos < MIN_COSINE:
        raise SystemExit(f"BLOCKED: cache/text.pt does not match the raw titles (min cosine < {MIN_COSINE})")
    result = gate(inputs, make_split(inputs, cfg, cfg["tune_split"]))
    out = Path(cfg["paths"]["results"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "tag_gate.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
