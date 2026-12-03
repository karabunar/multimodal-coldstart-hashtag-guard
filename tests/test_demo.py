import torch

from crossmodal_guard.demo import analyze
from crossmodal_guard.model import Recommender


def make_state(n=30, d=8, users=25, tau=0.9):
    torch.manual_seed(0)
    base = torch.nn.functional.normalize(torch.randn(n, d), dim=1)
    feats = {"text": base.clone(), "cover": base.clone(), "frames": base.clone()}
    model = Recommender(["text", "cover", "frames"], d, 8)
    proto = torch.nn.functional.normalize(torch.randn(d), dim=0)
    ctx = dict(titles_by_row={i: f"t # tag{i % 3}" for i in range(n)}, tags=["a", "b", "c"], prototype=proto,
               encode_text=lambda xs: torch.randn(len(xs), d))
    repair = torch.nn.functional.normalize(torch.randn(n, d), dim=1)
    return dict(feats=feats, model=model, ctx=ctx, tau=tau, users=torch.randn(users, 8), mu=torch.zeros(d), repair=repair)


def test_corrupted_item_has_lower_alignment_and_is_repaired_when_below_tau():
    st = make_state()
    clean, bad = analyze(3, "clean", st), analyze(3, "clickbait", st)
    assert bad["score"] < clean["score"]
    assert bad["repaired"] and not analyze(3, "clickbait", {**st, "tau": -1.0})["repaired"]


def test_defended_audience_is_the_model_applied_to_the_repaired_text():
    st = make_state()
    out = analyze(3, "clickbait", st)
    assert out["repaired"]
    f = {k: v.clone() for k, v in st["feats"].items()}
    f["text"][3] = st["repair"][3]
    emb, _ = st["model"].item_embed(f, torch.tensor([3]))
    assert out["recs_defended"] == st["model"].score(st["users"], emb)[:, 0].topk(10).indices.tolist()


def test_alignment_score_uses_the_hub_mean():
    st = make_state()
    plain = analyze(3, "clean", st)["score"]
    shifted = analyze(3, "clean", {**st, "mu": torch.ones(8) / 8 ** 0.5})["score"]
    assert shifted != plain


def test_recommendation_lists_have_ten_unique_ids():
    out = analyze(3, "random_swap", make_state())
    for k in ("recs_clean", "recs_corrupted", "recs_defended"):
        assert len(out[k]) == 10 and len(set(out[k])) == 10


def test_custom_title_replaces_text_and_drop_conditions_are_never_repaired():
    st = make_state()
    out = analyze(3, "clean", st, custom_title="totally unrelated words")
    assert out["score"] != analyze(3, "clean", st)["score"]
    for c in ("drop_text", "drop_visual"):
        r = analyze(3, c, st)
        assert not r["repaired"] and r["weights_after"] == r["weights_before"]


def test_load_state_roundtrip(tmp_path):
    from crossmodal_guard.demo import load_state, save_state
    st = make_state()
    st["titles"] = {i: f"title {i}" for i in range(30)}
    save_state(st, str(tmp_path / "state.pt"))
    st2, titles = load_state(str(tmp_path / "state.pt"), st["ctx"]["encode_text"])
    assert titles[5] == "title 5" and st2["tau"] == 0.9
    a, b = analyze(3, "clickbait", st), analyze(3, "clickbait", st2)
    assert a["recs_defended"] == b["recs_defended"] and abs(a["score"] - b["score"]) < 1e-6
