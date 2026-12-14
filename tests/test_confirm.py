import json
import pickle
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from crossmodal_guard import confirm, demo
from crossmodal_guard.confirm import (CONFIRM_SPLITS, DECIDING, RHOS, TRAIN_SEEDS, Plan, boot_ci, check_code,
                                      check_files, check_ready, combine_splits, criterion_details, details_verdict,
                                      make_plan, planned_keys)
from crossmodal_guard.criteria import judge, required_keys
from crossmodal_guard.evaluation import bootstrap_ci
from crossmodal_guard.experiment import RECS, corruption_seed, evaluate
from crossmodal_guard.scenarios import CONDITIONS, CORRUPTED
from crossmodal_guard.variants import VARIANTS
from scripts import confirm as confirm_script
from tests.test_criteria import fake_results
from tests.test_demo import make_state
from tests.test_experiment import CFG, HARD, INPUTS, SPLIT, jittered_encode, tiny_run

FROZEN = {"guard": {"tag_pct": 20, "title_pct": 20, "fallback": "repair", "k": 3}, "hard": {"pct": 30, "k": 3},
          "hard_old": {"pct": 40, "k": 3}, "template": "{}", "feasible": {"guard": True, "hard": True}}


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


def repo_with_frozen(tmp_path, commit=True) -> Path:
    """A git repository with configs/guard_frozen.yaml, committed unless `commit` is False."""
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    git(repo, "init", "-q")
    frozen = repo / "configs" / "guard_frozen.yaml"
    frozen.write_text(yaml.safe_dump(FROZEN))
    if commit:
        git(repo, "add", "configs/guard_frozen.yaml")
        git(repo, "commit", "-q", "-m", "freeze")
    return frozen


# check_ready

def test_refuses_second_run(tmp_path):
    frozen = tmp_path / "f.yaml"
    frozen.write_text("x: 1")
    (tmp_path / "verdict.json").write_text("{}")
    with pytest.raises(SystemExit, match="verdict.json"):
        check_ready(str(frozen), str(tmp_path))


def test_refuses_a_missing_frozen_file(tmp_path):
    with pytest.raises(SystemExit, match="missing"):
        check_ready(str(tmp_path / "f.yaml"), str(tmp_path / "out"))


def test_refuses_a_frozen_file_outside_git(tmp_path):
    frozen = tmp_path / "f.yaml"
    frozen.write_text("x: 1")
    with pytest.raises(SystemExit, match="not committed"):
        check_ready(str(frozen), str(tmp_path / "out"))


def test_accepts_a_committed_frozen_file_and_refuses_it_once_changed(tmp_path):
    frozen = repo_with_frozen(tmp_path)
    check_ready(str(frozen), str(tmp_path / "out"))  # no verdict yet: passes
    frozen.write_text("guard: changed\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        check_ready(str(frozen), str(tmp_path / "out"))
    git(frozen.parents[1], "add", "configs/guard_frozen.yaml")  # staged is not committed either
    with pytest.raises(SystemExit, match="uncommitted"):
        check_ready(str(frozen), str(tmp_path / "out"))


@pytest.mark.parametrize("stage", [False, True])
def test_refuses_an_uncommitted_frozen_file(tmp_path, stage):
    frozen = repo_with_frozen(tmp_path, commit=False)
    if stage:
        git(frozen.parents[1], "add", "configs/guard_frozen.yaml")
    with pytest.raises(SystemExit, match="commit"):
        check_ready(str(frozen), str(tmp_path / "out"))


def test_check_code_refuses_uncommitted_code_only_when_strict(tmp_path):
    frozen = repo_with_frozen(tmp_path)
    repo = frozen.parents[1]
    clean = check_code(repo, strict=True)
    assert len(clean["commit"]) == 40 and clean["dirty"] == []
    (repo / "scripts").mkdir()
    (repo / "scripts" / "new.py").write_text("x = 1\n")
    (repo / "notes.txt").write_text("not code\n")
    with pytest.raises(SystemExit, match="scripts/new.py"):
        check_code(repo, strict=True)
    assert check_code(repo, strict=False)["dirty"] == ["?? scripts/new.py"]


def test_check_files_names_every_missing_input(tmp_path):
    cfg = {"paths": {"raw": str(tmp_path / "raw"), "cache": str(tmp_path / "cache")}}
    with pytest.raises(SystemExit, match="MicroLens-50k_pairs.tsv") as e:
        check_files(cfg)
    assert "text.pt" in str(e.value)
    for name in confirm.RAW_FILES:
        (tmp_path / "raw").mkdir(exist_ok=True)
        (tmp_path / "raw" / name).write_text("")
    for name in confirm.CACHE_FILES:
        (tmp_path / "cache").mkdir(exist_ok=True)
        (tmp_path / "cache" / name).write_text("")
    check_files(cfg)


# the plan

def config(tmp_path, **changes):
    return {**CFG, "train_seeds": [0, 1, 2], "confirm_splits": [1, 2], "tune_split": 0, "bootstrap_n": 50,
            "paths": {"raw": str(tmp_path / "data"), "cache": str(tmp_path / "cache"),
                      "results": str(tmp_path / "results")}, **changes}


def test_the_real_plan_is_the_pre_registered_one(tmp_path):
    plan = make_plan(config(tmp_path), dry_run=False)
    assert (plan.splits, plan.pool, plan.train_seeds, plan.epochs) == ((1, 2), "test", (0, 1, 2), CFG["epochs"])
    assert (plan.conditions, plan.rhos, plan.variants, plan.recs) == (CONDITIONS, (0.5, 0.1), VARIANTS, RECS)
    assert plan.out == tmp_path / "results" / "confirm" and plan.n_boot == 50 and not plan.dry_run
    assert CONFIRM_SPLITS == (1, 2) and TRAIN_SEEDS == (0, 1, 2) and RHOS == (0.5, 0.1)


@pytest.mark.parametrize("override", [{"out": "x"}, {"seeds": [0]}, {"epochs": 1}])
def test_the_real_plan_takes_no_dry_run_override(tmp_path, override):
    with pytest.raises(SystemExit, match="dry run"):
        make_plan(config(tmp_path), dry_run=False, **override)


@pytest.mark.parametrize("changes", [{"confirm_splits": [1]}, {"confirm_splits": [0, 2]}, {"train_seeds": [0, 1]}])
def test_the_real_plan_refuses_a_config_that_departs_from_the_pre_registration(tmp_path, changes):
    with pytest.raises(SystemExit, match="pre-registered"):
        make_plan(config(tmp_path, **changes), dry_run=False)


def test_the_dry_plan_reads_the_tuning_split_validation_items_only(tmp_path, monkeypatch):
    plan = make_plan(config(tmp_path), dry_run=True, out=str(tmp_path / "scratch"), seeds=[0], epochs=1)
    assert (plan.splits, plan.pool, plan.train_seeds, plan.epochs) == ((0,), "val", (0,), 1)
    assert plan.out == tmp_path / "scratch" and plan.dry_run
    made = []
    monkeypatch.setattr(confirm.tempfile, "mkdtemp", lambda prefix: made.append(prefix) or str(tmp_path / "t"))
    default = make_plan(config(tmp_path), dry_run=True)  # a fresh temporary directory by default
    assert default.out == tmp_path / "t" and made == ["confirm_dry_"]
    assert (default.train_seeds, default.epochs) == ((0, 1, 2), CFG["epochs"])


@pytest.mark.parametrize("out", ["results/confirm", "results/confirm/sub", "results/./confirm"])
def test_the_dry_run_never_writes_to_the_confirmation_directory(tmp_path, out):
    cfg = config(tmp_path)
    with pytest.raises(SystemExit, match="confirm"):
        make_plan(cfg, dry_run=True, out=str(tmp_path / out))
    by_hand = Plan(**plan_args(out=tmp_path / out))
    with pytest.raises(SystemExit, match="never writes"):
        confirm.run(cfg, tmp_path / "f.yaml", by_hand, load=lambda: pytest.fail("loaded"), log=lambda m: None)
    assert not (tmp_path / "results").exists()


def plan_args(**changes):
    args = dict(dry_run=True, splits=(0,), pool="val", train_seeds=(0,), epochs=1, conditions=CONDITIONS, rhos=RHOS,
                variants=VARIANTS, recs=RECS, n_boot=50, out=Path("/tmp/x"))
    return {**args, **changes}


@pytest.mark.parametrize("changes", [{"pool": "test"}, {"splits": (1,)}, {"splits": (0, 2)}, {"splits": ()}])
def test_a_dry_plan_cannot_reach_a_confirmation_split_or_a_test_pool(changes):
    with pytest.raises(ValueError, match="dry run"):
        Plan(**plan_args(**changes))


@pytest.mark.parametrize("changes", [{"pool": "val"}, {"splits": (1,)}, {"train_seeds": (0, 1)},
                                     {"rhos": (0.5,)}, {"variants": VARIANTS[:-1]}, {"conditions": CONDITIONS[:-1]}])
def test_a_real_plan_must_be_the_pre_registered_one(changes):
    real = plan_args(dry_run=False, splits=(1, 2), pool="test", train_seeds=(0, 1, 2), epochs=10)
    Plan(**real)
    with pytest.raises(ValueError, match="pre-registered"):
        Plan(**{**real, **changes})


@pytest.mark.parametrize("changes,match", [({"conditions": ("clean", "spam")}, "spam"), ({"rhos": (0.5, 0.0)}, "rho"),
                                           ({"variants": ("guard", "hard_repair_old")}, "hard_repair_old"),
                                           ({"recs": ("R3",)}, "R3"), ({"rhos": (0.5,)}, "criteria need")])
def test_a_plan_is_validated_before_anything_runs(changes, match):
    with pytest.raises(ValueError, match=match):
        Plan(**plan_args(**changes))


def test_planned_keys_are_the_cells_evaluate_returns_and_cover_the_criteria():
    assert set(required_keys()) <= planned_keys(CONDITIONS, RHOS, VARIANTS, RECS)
    small = (("clean", "spam_rare", "drop_text"), (0.5, 0.1), ("no_guard", "guard"), ("R1", "R2", "frames"))
    res = evaluate(*tiny_run(*small[:2], variants=small[2], recs=small[3], seeds=(0,)), hard_old=HARD)
    assert set(res) == planned_keys(*small)


# what is collected while evaluate runs

@cache
def collected():
    rows = SPLIT.test_rows
    collector = confirm.Collector(rows, confirm.warm_tag_counts(INPUTS.titles_by_row, SPLIT.warm_rows.tolist()))
    res = evaluate(*tiny_run(conditions=("clean", "spam_popular", "clickbait", "drop_text"), variants=VARIANTS,
                             recs=("R1",), seeds=(0, 1)), hard_old=HARD, observe=collector)
    return collector.data, res


def test_actions_are_collected_for_the_deciding_variants_where_the_guard_is_on():
    data, _ = collected()
    keys = {k[1:] for k in data["actions"]}
    assert keys == {(c, rho, v) for c, rho in (("clean", 0.0), ("spam_popular", 0.5), ("clickbait", 0.5))
                    for v in DECIDING}
    assert {k[0] for k in data["actions"]} == {0, 1}
    n = len(SPLIT.test_rows)
    for value in data["actions"].values():
        assert value["action"].shape == value["attacked"].shape == value["dropped"].shape == (n,)
        assert set(np.unique(value["action"])) <= set(range(len(confirm.ACTIONS)))


def test_actions_are_the_decisions_of_the_variant():
    data, _ = collected()
    clean = data["actions"][(0, "clean", 0.0, "guard")]
    assert not clean["attacked"].any()
    spam = data["actions"][(1, "spam_popular", 0.5, "guard")]
    assert spam["attacked"].sum() == round(0.5 * len(SPLIT.test_rows))
    assert spam["dropped"][spam["attacked"]].sum() > 0  # the injected tags are the ones it drops


def test_detection_material_is_collected_from_the_guard_on_corrupted_conditions():
    data, _ = collected()
    assert set(data["items"]) == {(s, c, 0.5) for s in (0, 1) for c in ("spam_popular", "clickbait")}
    assert set(data["tags"]) == {(s, "spam_popular", 0.5) for s in (0, 1)}
    tags = data["tags"][(0, "spam_popular", 0.5)]
    assert len(tags["clip"]) == len(tags["frequency"]) == len(tags["injected"]) and tags["injected"].any()
    items = data["items"][(0, "clickbait", 0.5)]
    assert items["attacked"].sum() == round(0.5 * len(SPLIT.test_rows)) and items["has_visual"].all()


def test_the_frequency_detector_counts_warm_titles():
    data, _ = collected()
    tags = data["tags"][(0, "spam_popular", 0.5)]
    # every injected tag is a popular warm tag: it appears in at least one warm title
    assert (tags["frequency"][tags["injected"]] >= 1).all()


# reporting

def test_boot_ci_equals_the_bootstrap_of_evaluation():
    rng = np.random.default_rng(3)
    cols = rng.random((500, 4))
    mean, lo, hi = boot_ci(cols, 200)
    for j in range(4):
        assert np.allclose((mean[j], lo[j], hi[j]), bootstrap_ci(cols[:, j], 200), atol=1e-12)


@pytest.mark.parametrize("kwargs", [{}, {"guard": 0.0}, {"clean_guard": 0.27}, {"attack_raises": False},
                                    {"guard_share_drop": 0.0}, {"guard": 0.31}])
def test_details_agree_with_judge(kwargs):
    res = fake_results(**kwargs)
    details = criterion_details(res, 200)
    assert details_verdict(details) == judge(res, 200)
    assert list(details) == [f"c{i}" for i in range(1, 8)]


def test_details_report_blocklist_and_old_hard_repair_without_counting_them():
    res = fake_results()
    for cond in ("spam_popular", "spam_rare"):
        res[("R1", "hard_repair_old", cond, 0.5)] = res[("R1", "guard", cond, 0.5)]  # as good as the guard
    details = criterion_details(res, 200)
    extra = [d for c in ("c2", "c3") for d in details[c] if not d["counts"]]
    assert {d["comparison"].split(" - ")[1].split(",")[0] for d in extra} == {"R1 hard_repair_old", "R1 blocklist"}
    assert details_verdict(details)["c2"] is True and details_verdict(details)["c3"] is True


def test_combine_splits_needs_exactly_the_expected_splits():
    v = {"c1": True}
    assert combine_splits({1: v, 2: v}, (1, 2)) == {"c1": True}
    for given in ({1: v}, {1: v, 2: v, 3: v}, {0: v, 1: v}):
        with pytest.raises(SystemExit, match="splits"):
            combine_splits(given, (1, 2))


def test_the_verdict_is_what_the_demo_reads(tmp_path):
    verdicts = {1: judge(fake_results(), 50), 2: judge(fake_results(guard=0.0), 50)}
    combined = combine_splits(verdicts, (1, 2))
    verdict = confirm.build_verdict(verdicts, combined, {s: criterion_details(fake_results(), 50) for s in verdicts},
                                    {"dry_run": False})
    loaded = json.loads(json.dumps(verdict, allow_nan=False))
    assert list(loaded["combined"]) == list(demo.CRITERIA) == [f"c{i}" for i in range(1, 8)]
    assert all(v is None or isinstance(v, bool) for v in loaded["combined"].values())
    assert set(loaded["splits"]) == {"1", "2"} and set(loaded["details"]) == {"1", "2"}
    note = demo.scope_note(make_state(verdict=loaded))
    met, rest = note.split("**Not met:**")
    assert "C1," in met and "C2," not in met and "C2," in rest  # split 2 fails c2, so the combined verdict does
    assert "pending" not in note


# the whole run on the tiny world

def tiny_world(tmp_path):
    frozen = repo_with_frozen(tmp_path)
    return config(tmp_path), frozen, frozen.parents[1]


def do_run(cfg, frozen, root, plan, **kwargs):
    return confirm.run(cfg, frozen, plan, load=lambda: INPUTS, root=root, cpu_encoder=lambda: jittered_encode,
                       log=lambda message: None, **kwargs)


def spy(monkeypatch, name, calls):
    real = getattr(confirm, name)
    monkeypatch.setattr(confirm, name, lambda *a, **k: calls.append((name, a, k)) or real(*a, **k))


TABLES = ("metrics.csv", "visibility.csv", "detection.csv", "actions.csv", "profile.csv")


def test_dry_run_takes_the_whole_path_on_split_0_validation_items_only(tmp_path, monkeypatch):
    cfg, frozen, root = tiny_world(tmp_path)
    calls = []
    for name in ("make_split", "evaluate", "train_models"):
        spy(monkeypatch, name, calls)
    plan = make_plan(cfg, dry_run=True, out=str(tmp_path / "scratch"), seeds=[0], epochs=1)
    verdict = do_run(cfg, frozen, root, plan)
    assert {a[2] for name, a, _ in calls if name == "make_split"} == {0}
    assert {a[2] for name, a, _ in calls if name == "evaluate"} == {"val"}
    assert {a[1].seed for name, a, _ in calls if name in ("evaluate", "train_models")} == {0}
    assert not (tmp_path / "results").exists()  # nothing outside the scratch directory
    out = tmp_path / "scratch"
    assert all((out / t).is_file() for t in TABLES) and (out / "verdict.json").is_file()
    assert verdict["run"]["dry_run"] and verdict["run"]["pool"] == "val" and set(verdict["splits"]) == {"0"}
    assert set(verdict["combined"]) == set(demo.CRITERIA)
    with pytest.raises(SystemExit, match="verdict.json"):  # and never twice into the same directory
        do_run(cfg, frozen, root, plan)


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """The real run on the tiny world, once (its out directory is then only read)."""
    cfg, frozen, root = tiny_world(tmp_path_factory.mktemp("real"))
    plan = make_plan(cfg, dry_run=False)
    return cfg, frozen, root, plan, do_run(cfg, frozen, root, plan)


def test_real_run_judges_both_confirmation_splits_on_the_test_items(real):
    cfg, frozen, root, plan, verdict = real
    assert set(verdict["splits"]) == {"1", "2"} and not verdict["run"]["dry_run"]
    assert verdict["run"]["pool"] == "test" and verdict["run"]["corruption_seeds"] == {"0": 0, "1": 1, "2": 2}
    raw = {s: pickle.loads((plan.out / "raw" / f"split{s}.pkl").read_bytes()) for s in (1, 2)}
    by_split = {s: judge(raw[s]["res"], plan.n_boot) for s in (1, 2)}
    assert verdict["splits"] == {str(s): v for s, v in by_split.items()}
    assert verdict["combined"] == combine_splits(by_split, (1, 2))
    assert verdict["run"]["frozen"] == FROZEN and verdict["run"]["code"]["dirty"] == []
    written = json.loads((plan.out / "verdict.json").read_text())
    assert written == verdict and demo.scope_note(make_state(verdict=written)).count("- C") == 7


def test_real_run_writes_every_table(real):
    cfg, frozen, root, plan, verdict = real
    tables = {t: pd.read_csv(plan.out / t) for t in TABLES}
    metrics = tables["metrics.csv"]
    assert len(metrics) == 2 * len(planned_keys(CONDITIONS, RHOS, VARIANTS, RECS)) and set(metrics.split) == {1, 2}
    assert {"ndcg", "ndcg_lo", "ndcg_hi", "recall", "mrr", "ndcg_diff", "ndcg_diff_lo"} <= set(metrics.columns)
    assert "hard_repair_old" in set(metrics.variant)
    vis = tables["visibility.csv"]
    assert {"share", "share_clean", "lift", "raise_lo", "vs_no_guard_lo"} <= set(vis.columns)
    assert "clean" not in set(vis.cond)
    det = tables["detection.csv"]
    assert set(det.detector) == {"clip", "frequency", "guard_title", "full_title"}
    assert set(det[det.level == "tag"].cond) == {"spam_popular", "spam_rare"}
    assert set(det[det.level == "item"].cond) == set(CORRUPTED)
    assert set(det.seed.astype(str)) == {"0", "1", "2", "all"}
    actions = tables["actions.csv"]
    assert set(actions.variant) == set(DECIDING) and {"keep", "clean", "repair", "visual_only"} <= set(actions.columns)
    assert (actions[["keep", "clean", "repair", "visual_only"]].sum(1) == actions.n).all()
    profile = tables["profile.csv"]
    assert list(profile.device) == ["cpu"] and (profile.ms_per_item > 0).all()


def test_a_crash_in_reporting_leaves_no_verdict_and_resume_reuses_the_saved_results(tmp_path, monkeypatch, real):
    cfg, frozen, root = tiny_world(tmp_path)
    plan = make_plan(cfg, dry_run=False)
    monkeypatch.setattr(confirm, "detection_table", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        do_run(cfg, frozen, root, plan)
    assert not (plan.out / "verdict.json").exists() and not list(plan.out.glob("verdict.json*"))
    assert all((plan.out / "raw" / f"split{s}.pkl").is_file() for s in (1, 2))
    monkeypatch.undo()
    with pytest.raises(SystemExit, match="resume"):  # an earlier attempt is never silently overwritten
        do_run(cfg, frozen, root, plan)
    for name in ("evaluate", "train_models", "make_split"):
        monkeypatch.setattr(confirm, name, lambda *a, **k: pytest.fail("re-evaluated"))
    verdict = do_run(cfg, frozen, root, plan, resume=True)
    assert verdict["combined"] == real[4]["combined"] and verdict["splits"] == real[4]["splits"]
    assert len(verdict["run"]["attempts"]) == 2 and verdict["run"]["attempts"][1]["resume"]


def test_resume_reuses_saved_models_of_an_interrupted_split(tmp_path, monkeypatch):
    cfg, frozen, root = tiny_world(tmp_path)
    plan = make_plan(cfg, dry_run=True, out=str(tmp_path / "scratch"), seeds=[0, 1], epochs=1)
    monkeypatch.setattr(confirm, "evaluate", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        do_run(cfg, frozen, root, plan)
    assert len(list((plan.out / "models").glob("split0_seed*_*.pt"))) == 2 * 4
    monkeypatch.undo()
    monkeypatch.setattr(confirm, "train_models", lambda *a, **k: pytest.fail("retrained"))
    assert do_run(cfg, frozen, root, plan, resume=True)["run"]["dry_run"]


def test_resume_refuses_a_different_plan(tmp_path, monkeypatch):
    cfg, frozen, root = tiny_world(tmp_path)
    plan = make_plan(cfg, dry_run=True, out=str(tmp_path / "scratch"), seeds=[0], epochs=1)
    monkeypatch.setattr(confirm, "evaluate", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        do_run(cfg, frozen, root, plan)
    other = make_plan(cfg, dry_run=True, out=str(tmp_path / "scratch"), seeds=[0], epochs=2)
    with pytest.raises(SystemExit, match="plan"):
        do_run(cfg, frozen, root, other, resume=True)


def test_stale_text_features_stop_the_run_before_training(tmp_path, monkeypatch):
    cfg, frozen, root = tiny_world(tmp_path)
    plan = make_plan(cfg, dry_run=True, out=str(tmp_path / "s"), seeds=[0], epochs=1)
    monkeypatch.setattr(confirm, "check_text_cache", lambda inputs: (0.5, 0.8, 200))
    monkeypatch.setattr(confirm, "train_models", lambda *a, **k: pytest.fail("trained"))
    with pytest.raises(SystemExit, match="BLOCKED"):
        do_run(cfg, frozen, root, plan)
    monkeypatch.undo()  # an attempt that computed nothing needs no --resume, but is listed
    attempts = do_run(cfg, frozen, root, plan)["run"]["attempts"]
    assert [a["resume"] for a in attempts] == [False, False]


def test_uncommitted_code_stops_the_real_run_before_loading(tmp_path):
    cfg, frozen, root = tiny_world(tmp_path)
    (root / "configs" / "guard.yaml").write_text("x: 1\n")
    with pytest.raises(SystemExit, match="guard.yaml"):
        confirm.run(cfg, frozen, make_plan(cfg, dry_run=False), load=lambda: pytest.fail("loaded"), root=root,
                    log=lambda m: None)


def test_script_runs_the_dry_run_and_refuses_real_mode_overrides(tmp_path, monkeypatch):
    cfg_path = tmp_path / "configs" / "guard.yaml"
    cfg_path.parent.mkdir()
    cfg_path.write_text(yaml.safe_dump(config(tmp_path)))
    seen = []
    monkeypatch.setattr(confirm_script, "run", lambda cfg, frozen, plan, resume: seen.append((frozen, plan, resume))
                        or {"combined": {}})
    assert confirm_script.main(["--version", "1", "--config", str(cfg_path), "--dry-run", "--out", str(tmp_path / "s"), "--seeds", "0",
                               "--epochs", "1"]) == 0
    (frozen, plan, resume), = seen
    assert frozen == cfg_path.parent / "guard_frozen.yaml" and plan.dry_run and plan.train_seeds == (0,)
    assert not resume
    with pytest.raises(SystemExit, match="dry run"):
        confirm_script.main(["--version", "1", "--config", str(cfg_path), "--epochs", "1"])
    confirm_script.main(["--version", "1", "--config", str(cfg_path), "--resume"])
    assert not seen[-1][1].dry_run and seen[-1][2]


def test_the_corruption_seeds_reported_are_those_of_evaluate():
    assert [corruption_seed("test", s) for s in TRAIN_SEEDS] == [0, 1, 2]
