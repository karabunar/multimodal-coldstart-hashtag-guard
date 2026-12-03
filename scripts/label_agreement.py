"""Agreement between the AI labels (docs/labels/claude.csv) and the owner's labels (docs/labels/human.csv), then the
frozen guard on those real hashtags.
Usage: python scripts/label_agreement.py [--config configs/guard.yaml]
Run only after human.csv is filled. If kappa >= 0.6 the AI labels are used: tag AUROC (uyumsuz positive, uyumlu
negative, by a low guard score) and precision/recall of dropping tags below split 1's tag_tau. Otherwise the same
numbers are given for the human subset only, as a description. The guard is calibrated on split 1's warm items with
the template and parameters of configs/guard_frozen.yaml (next to the config). Writes docs/labels/result.json
(strict JSON: a metric that is undefined, such as the drop rate of a label nobody used, is null)."""
import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.config import load_config
from crossmodal_guard.defense import visual
from crossmodal_guard.experiment import check_text_cache, load_inputs, make_split
from crossmodal_guard.guard import Guard, GuardParams
from crossmodal_guard.labels import LABELS, SPLIT, agreement, json_text, read_marks, score_marks, tag_metrics

LABELS_DIR = Path("docs/labels")
MIN_COSINE = 0.999


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/guard.yaml")
    config = Path(ap.parse_args(argv).config)
    cfg = load_config(config)
    claude, human = read_marks(LABELS_DIR / "claude.csv"), read_marks(LABELS_DIR / "human.csv")
    agree = agreement(claude, human)  # ValueError on an empty or unknown label, before anything is loaded
    print(f"kappa {agree['kappa']:.3f} over {agree['n']} marks, usable: {agree['usable']}")
    used, marks = ("claude", claude) if agree["usable"] else ("human", human)

    frozen = yaml.safe_load((config.parent / "guard_frozen.yaml").read_text())
    inputs = load_inputs(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    max_abs, min_cos, n = check_text_cache(inputs)
    if min_cos < MIN_COSINE:
        raise SystemExit(f"BLOCKED: cache/text.pt does not match the raw titles (min cosine {min_cos:.6f}, {n} items)")
    split = make_split(inputs, cfg, SPLIT)
    outside = set(marks.item) - split.test
    if outside:
        raise SystemExit(f"{len(outside)} labelled items are not cold-test items of split {SPLIT}, e.g. {min(outside)}")
    guard = Guard.calibrate(GuardParams(**frozen["guard"]), inputs.feats, split.warm_rows, inputs.titles_by_row,
                            inputs.text_cache, frozen["template"])
    scores = score_marks(guard, marks, visual(inputs.feats), inputs.id2row)

    result = {"split": SPLIT, "agreement": agree, "labels_used": used, "evidence": agree["usable"],
              "note": ("AI labels (Claude), checked against the owner's subset" if agree["usable"] else
                       "kappa < 0.6: AI labels are not evidence; human subset only, descriptive"),
              "counts": {name: {l: int((m.label.str.strip() == l).sum()) for l in LABELS}
                         for name, m in (("claude", claude), ("human", human))},
              "template": frozen["template"], "guard": frozen["guard"], "tag_tau": guard.tag_tau,
              "metrics": tag_metrics(marks.label, scores, guard.tag_tau)}
    text = json_text(result)  # strict JSON: an undefined metric (nan) is null
    (LABELS_DIR / "result.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
