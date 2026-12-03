import numpy as np
import torch

from crossmodal_guard.evaluation import measure
from crossmodal_guard.evaluation import conflict_auroc, run_grid, verdict

CFG = {"modalities": ["text", "cover", "frames"], "dim": 8, "epochs": 2, "lr": 0.01, "batch_size": 16,
       "rho": [0.5], "ks": [5], "tau_pct": 10.0, "temp": 0.01, "train_seeds": [0], "bootstrap_n": 50}


def tiny_ctx(n=120, d=8):
    torch.manual_seed(0)
    base = torch.nn.functional.normalize(torch.randn(n, d), dim=1)
    feats = {"text": base + 0.05 * torch.randn(n, d), "cover": base.clone(), "frames": base.clone()}
    feats = {k: torch.nn.functional.normalize(v, dim=1) for k, v in feats.items()}
    ids = list(range(n))
    warm, val, test = set(ids[:80]), set(ids[80:100]), set(ids[100:])
    g = np.random.default_rng(0)
    hist = [list(g.choice(n, 6, replace=False)) for _ in range(150)]
    hist = [[int(i) for i in h] for h in hist]
    ctx = dict(id2row={i: i for i in ids}, titles_by_row={i: f"t # tag{i % 5}" for i in ids},
               views_by_row={i: i for i in ids}, warm=warm, cold_val=val, cold_test=test, histories=hist,
               encode_text=lambda xs: torch.randn(len(xs), d))
    return feats, ctx


def test_grid_rows_and_policy_semantics():
    feats, ctx = tiny_ctx()
    df, per_user = run_grid(CFG, feats, ctx)
    models = {"text", "cover", "frames", "fusion_naive", "fusion_soft", "fusion_hard",
              "ctrl_shuffled", "ctrl_constant", "ctrl_random_gate", "ctrl_hard_shuffled", "ctrl_hard_mean"}
    conds = {"clean", "hashtag_spam", "clickbait", "random_swap", "drop_text", "drop_visual"}
    assert set(df.model) == models and set(df.condition) == conds
    assert len(df) == len(models) * (1 + 5 * 1) and "ndcg@5" in df and "mrr" in df
    # policy is off for drop_visual: defended == naive
    g = lambda m, c: df[(df.model == m) & (df.condition == c)]["ndcg@5"].iloc[0]
    assert g("fusion_soft", "drop_visual") == g("fusion_naive", "drop_visual")
    assert g("fusion_hard", "drop_visual") == g("ctrl_hard_shuffled", "drop_visual") == g("ctrl_hard_mean", "drop_visual")
    # policy is on for clean: soft differs from naive
    assert g("fusion_soft", "clean") != g("fusion_naive", "clean")
    assert ("fusion_soft", "clickbait", 0.5) in per_user


def test_conflict_auroc_perfect_when_corrupted_have_lower_alignment():
    s = torch.tensor([0.1, 0.2, 0.8, 0.9])
    assert conflict_auroc(s, torch.tensor([True, True, False, False])) == 1.0


def test_measure_keys():
    r = measure(lambda: sum(range(1000)), n_warmup=1, n_runs=3)
    assert {"ms", "gpu_mb", "rss_mb"} <= set(r)


def test_verdict_detects_defended_beating_controls():
    g = np.random.default_rng(0)
    base = g.random(300)
    pu = {}
    for cond in ["hashtag_spam", "clickbait", "random_swap"]:
        pu[("fusion_soft", cond, 0.5)] = base + 0.3
        for c in ["ctrl_shuffled", "ctrl_constant", "ctrl_random_gate"]:
            pu[(c, cond, 0.5)] = base
    pu[("fusion_soft", "clean", 0)] = base
    pu[("fusion_naive", "clean", 0)] = base
    v = verdict(pu, {"bootstrap_n": 50}, defended="fusion_soft")
    assert v["claim_passes"] and v["clean_harm_ok"]


def test_grid_runs_with_features_on_gpu():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    feats, ctx = tiny_ctx()
    cfg = {**CFG, "train_seeds": [0]}
    df, _ = run_grid(cfg, {k: v.cuda() for k, v in feats.items()}, ctx)
    assert len(df) == 66


def test_grid_without_frames_modality_uses_cover_alignment_and_drops_frames_baseline():
    feats, ctx = tiny_ctx()
    feats = {**feats, "frames": torch.zeros_like(feats["cover"])}
    cfg = {**CFG, "modalities": ["text", "cover"]}
    df, _ = run_grid(cfg, feats, ctx)
    assert "frames" not in set(df.model)
    assert {"text", "cover", "fusion_naive"} <= set(df.model)
    assert df[df.model == "fusion_soft"]["ndcg@5"].notna().all()


def test_grid_reports_n_users_and_confidence_interval():
    feats, ctx = tiny_ctx()
    df, _ = run_grid(CFG, feats, ctx)
    assert (df.n_users > 0).all()
    assert ((df["ndcg@5_lo"] <= df["ndcg@5"]) & (df["ndcg@5"] <= df["ndcg@5_hi"])).all()


def test_drop_visual_works_when_frames_key_is_absent():
    from crossmodal_guard.evaluation import apply_condition
    feats = {"text": torch.ones(6, 4), "cover": torch.ones(6, 4)}
    f, m = apply_condition("drop_visual", 1.0, feats, torch.arange(3, 6), {}, 0)
    assert torch.all(f["cover"][3:] == 0) and torch.all(f["cover"][:3] == 1) and m.sum() == 3


def test_grid_passes_hub_mean_to_alignment_only_when_enabled(monkeypatch):
    import crossmodal_guard.evaluation as runner
    seen = []
    real = runner.alignment
    monkeypatch.setattr(runner, "alignment", lambda f, rows=None, mu=None: (seen.append(mu is not None), real(f, rows, mu))[1])
    feats, ctx = tiny_ctx()
    run_grid({**CFG, "hub_norm": True}, feats, ctx)
    assert seen and all(seen)
    seen.clear()
    run_grid(CFG, feats, ctx)
    assert seen and not any(seen)


def test_oracle_variants_only_with_flag_and_equal_naive_on_clean():
    feats, ctx = tiny_ctx()
    df, _ = run_grid(CFG, feats, ctx)
    assert not any(m.startswith("oracle") for m in df.model)
    df, _ = run_grid({**CFG, "oracle": True}, feats, ctx)
    assert {"oracle_soft", "oracle_hard"} <= set(df.model)
    clean = df[df.condition == "clean"].set_index("model")["ndcg@5"]  # nothing corrupted -> oracle changes nothing
    assert clean["oracle_soft"] == clean["fusion_naive"] and clean["oracle_hard"] == clean["fusion_naive"]


def _record_hard_calls(monkeypatch, cfg):
    import crossmodal_guard.evaluation as runner
    calls, real = [], runner.hard_fallback

    def spy(feats, rows, s, tau, warm_rows, k=10):
        calls.append((k, round(float(tau), 6), int((s < tau).sum())))
        return real(feats, rows, s, tau, warm_rows, k)
    monkeypatch.setattr(runner, "hard_fallback", spy)
    feats, ctx = tiny_ctx()
    df, _ = run_grid(cfg, feats, ctx)
    return df, calls


def test_hard_controls_exist_and_use_hard_k_and_hard_tau(monkeypatch):
    df, calls = _record_hard_calls(monkeypatch, {**CFG, "hard_tau_pct": 40.0, "hard_k": 3})
    assert {"ctrl_hard_shuffled", "ctrl_hard_mean"} <= set(df.model)
    assert {k for k, _, _ in calls} == {3} and len({t for _, t, _ in calls}) == 1
    _, default_calls = _record_hard_calls(monkeypatch, CFG)
    assert {k for k, _, _ in default_calls} == {10} and {t for _, t, _ in default_calls} != {t for _, t, _ in calls}


def test_shuffled_hard_control_replaces_as_many_items_as_the_real_policy(monkeypatch):
    _, calls = _record_hard_calls(monkeypatch, {**CFG, "hard_tau_pct": 40.0})
    assert calls and len(calls) % 2 == 0
    assert all(calls[i][2] == calls[i + 1][2] for i in range(0, len(calls), 2))  # (hard, shuffled) pairs


def test_verdict_for_hard_uses_hard_controls():
    g = np.random.default_rng(0)
    base = g.random(300)
    pu = {("fusion_hard", c, 0.5): base + 0.3 for c in ["hashtag_spam", "clickbait", "random_swap"]}
    for cond in ["hashtag_spam", "clickbait", "random_swap"]:
        for c in ["ctrl_hard_shuffled", "ctrl_hard_mean"]:
            pu[(c, cond, 0.5)] = base
    pu[("fusion_hard", "clean", 0.0)] = base
    pu[("fusion_naive", "clean", 0.0)] = base
    v = verdict(pu, {"bootstrap_n": 50}, defended="fusion_hard")
    assert v["claim_passes"] and v["clean_harm_ok"]
