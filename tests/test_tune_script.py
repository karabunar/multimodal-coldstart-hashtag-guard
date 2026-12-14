"""scripts/tune.py, versions 2 and 3, end to end on the tiny inputs of test_tuning: no dataset, no GPU."""
import json

import pandas as pd
import pytest

from crossmodal_guard import tuning_pooled, tuning_strict
from scripts import tune
from tests.test_tuning import INPUTS, SPLIT, fusion_models


@pytest.mark.parametrize("version, rule", [(2, tuning_pooled), (3, tuning_strict)])
def test_tune_over_splits_writes_tables_and_resumes(monkeypatch, tmp_path, capsys, version, rule):
    first = tmp_path / "guard"
    first.mkdir()
    (first / "tag_gate.json").write_text(json.dumps({"template": "{}"}))
    grid = rule.settings()[:2]
    monkeypatch.setattr(rule, "SPLITS", (0,))
    monkeypatch.setattr(rule, "settings", lambda: grid)
    monkeypatch.setattr(tune, "_inputs", lambda cfg: INPUTS)
    monkeypatch.setattr(tune, "make_split", lambda inputs, cfg, seed: SPLIT)
    monkeypatch.setattr(tune, "load_or_train", lambda *args: fusion_models())
    cfg = {"paths": {"results": str(first)}}

    tune.tune_over_splits(cfg, version)
    out = tmp_path / f"guard_v{version}" / "tune"
    assert len(pd.read_csv(out / "grid.csv")) == len(pd.read_csv(out / "summary.csv")) == 2
    assert set(pd.read_csv(out / "reference.csv")["variant"]) == {"no_guard", "hard_repair", "blocklist",
                                                                   "drop_all_tags"}
    assert "chosen" in capsys.readouterr().out

    tune.tune_over_splits(cfg, version)  # a second run measures no setting again
    assert len(pd.read_csv(out / "grid.csv")) == 2 and "setting 1/2" not in capsys.readouterr().out
