import torch

from microlens_robustness.app.demo import analyze
from microlens_robustness.models.recommender import Recommender


def make_state(n=30, d=8, users=25):
    torch.manual_seed(0)
    base = torch.nn.functional.normalize(torch.randn(n, d), dim=1)
    feats = {"text": base.clone(), "cover": base.clone(), "frames": base.clone()}
    model = Recommender(["text", "cover", "frames"], d, 8)
    proto = torch.nn.functional.normalize(torch.randn(d), dim=0)
    ctx = dict(titles_by_row={i: f"t # tag{i % 3}" for i in range(n)}, tags=["a", "b", "c"], prototype=proto,
               encode_text=lambda xs: torch.randn(len(xs), d))
    return dict(feats=feats, model=model, ctx=ctx, tau=0.9, users=torch.randn(users, 8))


def test_corrupted_item_has_lower_alignment_and_policy_cuts_text_weight():
    st = make_state()
    clean = analyze(3, "clean", st)
    bad = analyze(3, "clickbait", st)
    assert bad["score"] < clean["score"]
    assert bad["weights_after"][0] <= bad["weights_before"][0]
    assert clean["weights_after"][0] >= 0  # text is index 0


def test_recommendation_lists_have_ten_unique_ids():
    out = analyze(3, "random_swap", make_state())
    for k in ("recs_clean", "recs_corrupted", "recs_defended"):
        assert len(out[k]) == 10 and len(set(out[k])) == 10


def test_custom_title_replaces_text_and_drop_visual_has_no_policy():
    st = make_state()
    out = analyze(3, "clean", st, custom_title="totally unrelated words")
    assert out["score"] != analyze(3, "clean", st)["score"]
    dv = analyze(3, "drop_visual", st)
    assert dv["weights_after"] == dv["weights_before"]


def test_load_state_roundtrip(tmp_path):
    from microlens_robustness.app.demo import load_state, save_state
    st = make_state()
    st["titles"] = {i: f"title {i}" for i in range(30)}
    save_state(st, str(tmp_path / "state.pt"))
    st2, titles = load_state(str(tmp_path / "state.pt"), st["ctx"]["encode_text"])
    assert titles[5] == "title 5" and st2["tau"] == 0.9
    a, b = analyze(3, "clickbait", st), analyze(3, "clickbait", st2)
    assert a["recs_clean"] == b["recs_clean"] and abs(a["score"] - b["score"]) < 1e-6
