import json
import os
import runpy
import shutil
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from crossmodal_guard import demo
from crossmodal_guard.demo import DemoState, analyze, audience, build_ui, load_state, save_state
from crossmodal_guard.guard import Guard, GuardParams, TextCache
from crossmodal_guard.model import Recommender, user_matrix
from crossmodal_guard.recommenders import GatedFusion
from crossmodal_guard.space import APP
from tests.fakes import DIM, basis, encode

NAMES = ("cat", "dog", "car", "food")
GALLERY_TAGS = [("cat", "kitten")] * 12 + [("cat", "pet", "Cute Cat")] * 8 + [("car", "engine")] * 20
FRAMES_CAT = torch.stack([basis("cat")] * 3)


def make_state(fallback="repair", verdict=None, n_users=60, gallery_gap=None, visibility=None) -> DemoState:
    torch.manual_seed(0)
    gallery = torch.stack([basis("cat")] * 20 + [basis("car")] * 20)
    guard = Guard(GuardParams(tag_pct=10.0, title_pct=10.0, fallback=fallback, k=3), mu=torch.zeros(DIM),
                  tag_tau=0.5, title_tau=0.5, warm_scores=torch.linspace(0, 1, 50), pool_visual=gallery,
                  pool_text=gallery.clone(), text_cache=TextCache(encode))
    return DemoState(guard=guard, model=Recommender(["text", "cover", "frames"], DIM, 4).eval(),
                     users=torch.randn(n_users, 4), user_histories=[[i % 12, (i * 5 + 1) % 12] for i in range(n_users)],
                     showcase_size=12,
                     gallery_visual=gallery, gallery_tags=GALLERY_TAGS,
                     items={7: {"title": "cat # cat", "frames": FRAMES_CAT.clone()},
                            9: {"title": "", "frames": torch.stack([basis("car")])}},
                     verdict=verdict, gallery_gap=gallery_gap, visibility=visibility)


STATE = make_state()


def test_analyze_flags_tag_and_changes_nothing_for_matching_title():
    ok = analyze(FRAMES_CAT, "cat # cat", STATE)
    assert ok.decision.action == "keep" and ok.before == ok.after and ok.warnings == []
    bad = analyze(FRAMES_CAT, "cat # cat # car", STATE)
    assert bad.decision.action == "clean" and len(bad.frame_scores) == len(FRAMES_CAT)
    assert [t.tag for t in bad.decision.tags if t.dropped] == ["car"]
    assert len(ok.before) == 8 and len(set(ok.before)) == 8 and set(ok.before) <= set(range(12))


def test_frame_scores_are_the_similarity_of_the_original_title_to_each_frame():
    frames = torch.stack([basis("cat"), 3 * basis("car")])
    assert analyze(frames, "car", STATE).frame_scores == pytest.approx([0.0, 1.0])


def test_item_visual_is_the_pool_of_unit_frames():
    frames = torch.stack([10 * basis("car"), basis("cat"), basis("cat")])
    d = analyze(frames, "cat", STATE).decision
    assert d.title_score == pytest.approx(2 / 5 ** 0.5)


@pytest.mark.parametrize("fallback", ["repair", "visual_only"])
def test_before_and_after_apply_the_model_to_the_original_and_the_guard_text(fallback):
    st = make_state(fallback)
    out = analyze(FRAMES_CAT, "car", st)
    assert out.decision.action == fallback
    visual = basis("cat")[None]
    rec = GatedFusion(st.model, {}, {})

    def expected(text, present):
        feats = {"text": text[None].clone(), "cover": visual, "frames": visual}
        with torch.no_grad():
            if not present:
                feats["text"] = torch.zeros_like(visual)
            emb, _ = rec.model.item_embed(feats, torch.tensor([0]),
                                          text_scale=None if present else torch.zeros(1))
        return audience(emb[0], st)

    assert out.before == expected(basis("car"), True)
    assert out.after == expected(out.decision.text, out.decision.text_present)


def test_absent_text_embedding_matches_gated_fusion():
    st = make_state()
    visual, text = basis("cat"), basis("car")
    feats = {"text": text[None], "cover": visual[None], "frames": visual[None]}
    shown = torch.stack([basis(NAMES[i % 4]) for i in range(12)])
    warm, id2row = {m: shown for m in ("text", "cover", "frames")}, {i: i for i in range(12)}
    want = GatedFusion(st.model, warm, id2row).score(
        st.user_histories, feats, torch.tensor([0]), torch.tensor([False]))[:, 0]
    users = user_matrix(st.model, warm, id2row, st.user_histories)
    got = users @ demo.item_embedding(st.model, visual, text, present=False)
    assert torch.allclose(got, want)


def test_audience_counts_showcase_rows_among_the_fifty_best_users():
    st = make_state()
    users = torch.zeros(60, 4)
    users[:, 0] = torch.arange(60, 0, -1)  # users 50..59 are the ten worst
    histories = [[3, 1] if i < 30 else [1] if i < 50 else [11] for i in range(60)]
    st = replace(st, users=users, user_histories=histories)
    assert audience(torch.tensor([1.0, 0, 0, 0]), st) == [1, 3]
    assert audience(torch.tensor([[-1.0, 0, 0, 0]]), st)[0] == 1 and 11 in audience(torch.tensor([-1.0, 0, 0, 0]), st)


def test_audience_returns_at_most_eight_rows():
    st = replace(make_state(), user_histories=[list(range(12))] * 60)
    assert audience(torch.ones(4), st) == list(range(8))


def test_suggestions_are_frequent_tags_of_the_visual_neighbours_not_in_the_title():
    out = analyze(FRAMES_CAT, "hello # CAT", STATE)
    assert out.suggestions == ["kitten", "Cute Cat", "pet"]
    assert "car" not in out.suggestions and len(analyze(FRAMES_CAT, "x", STATE).suggestions) <= 5


def test_turkish_title_warns():
    assert analyze(FRAMES_CAT, "güzel kedi # cat", STATE).warnings
    assert "English" in analyze(FRAMES_CAT, "ŞEKER # cat", STATE).warnings[0]


@pytest.mark.parametrize("title", ["", "   ", None, "##", "#", "# car"])
def test_empty_or_degenerate_titles_fall_back_without_crashing(title):
    out = analyze(FRAMES_CAT, title, STATE)
    assert out.decision.action == "repair" and len(out.frame_scores) == 3 and out.after


def test_empty_title_warns_and_scores_nothing():
    out = analyze(FRAMES_CAT, "  ", STATE)
    assert out.frame_scores == [0.0] * 3 and "empty" in out.warnings[0]


def test_no_visual_signal_keeps_the_title_and_suggests_nothing():
    out = analyze(torch.empty(0, DIM), "car # car", STATE)
    assert out.decision.action == "keep" and out.suggestions == [] and out.frame_scores == []
    assert out.before == out.after and any("visual" in w for w in out.warnings)


def test_state_rejects_histories_outside_the_showcase():
    with pytest.raises(ValueError, match="showcase"):
        replace(make_state(), user_histories=[[12]])


def test_state_rejects_a_guard_whose_pool_is_not_the_gallery():
    st = make_state()
    with pytest.raises(ValueError, match="gallery"):
        replace(st, gallery_visual=torch.randn(40, DIM))
    with pytest.raises(ValueError, match="gallery"):
        replace(st, gallery_tags=GALLERY_TAGS[:-1])


@pytest.mark.parametrize("title", ["cat # car", "car # car", "", "cat # cat"])
def test_state_roundtrip(tmp_path, title):
    save_state(STATE, tmp_path / "s.pt")
    r = load_state(tmp_path / "s.pt", encode)
    a, b = analyze(FRAMES_CAT, title, STATE), analyze(FRAMES_CAT, title, r)
    assert (a.before, a.after, a.suggestions, a.frame_scores) == (b.before, b.after, b.suggestions, b.frame_scores)
    assert a.decision.action == b.decision.action and torch.equal(a.decision.text, b.decision.text)
    assert r.guard.params == STATE.guard.params and r.items.keys() == STATE.items.keys() and r.verdict is None


def test_saved_state_holds_only_demo_data(tmp_path):
    big = torch.randn(5000, DIM)
    st = make_state()
    gallery = big[:40]  # a view: saving it naively would ship all 5000 rows
    gallery.copy_(st.gallery_visual)
    guard = st.guard
    guard.pool_visual = gallery
    guard.text_cache(["secret warm title"])
    st = replace(st, gallery_visual=gallery, users=big[100:160, :4],
                      items={7: {"title": "cat", "frames": FRAMES_CAT, "extra": "secret warm title"}})
    save_state(st, tmp_path / "s.pt")
    assert (tmp_path / "s.pt").stat().st_size < 60_000
    assert b"secret warm title" not in (tmp_path / "s.pt").read_bytes()
    d = torch.load(tmp_path / "s.pt", weights_only=True)
    assert set(d) == {"guard", "model", "users", "user_histories", "showcase_size", "gallery_visual", "gallery_tags",
                      "items"}
    assert d["showcase_size"] == 12
    assert set(d["guard"]) == {"params", "mu", "tag_tau", "title_tau", "pool_text", "template"}  # no warm scores
    assert set(d["items"][7]) == {"title", "frames"}


def test_verdict_shipped_next_to_the_state_is_loaded(tmp_path):
    save_state(STATE, tmp_path / "s.pt")
    verdict = {"combined": {"c1": True, "c2": False, "c5": None}}
    (tmp_path / "verdict.json").write_text(json.dumps(verdict))
    assert load_state(tmp_path / "s.pt", encode).verdict == verdict


def test_broken_verdict_file_counts_as_pending(tmp_path):
    save_state(STATE, tmp_path / "s.pt")
    (tmp_path / "verdict.json").write_text("{not json")
    assert load_state(tmp_path / "s.pt", encode).verdict is None


@pytest.mark.parametrize("verdict", [None, {}, [], {"combined": 3}])
def test_scope_note_says_pending_without_a_usable_verdict(verdict):
    note = demo.scope_note(make_state(verdict=verdict))
    assert "pending" in note and "English" in note and "approxim" in note
    assert "Met:" not in note


def test_scope_note_lists_met_and_unmet_criteria():
    note = demo.scope_note(make_state(verdict={"combined": {
        "c1": True, "c2": False, "c3": True, "c4": True, "c5": None, "c6": False, "c7": True}}))
    met = note.split("**Met:**")[1].split("**Not met:**")[0]
    unmet = note.split("**Not met:**")[1].split("**Undetermined:**")[0]
    undetermined = note.split("**Undetermined:**")[1]
    assert all(c in met for c in ("C1", "C3", "C4", "C7")) and "C2" not in met
    assert "C2" in unmet and "C6" in unmet and "C5" in undetermined and "pending" not in note


def test_scope_note_marks_criteria_the_verdict_omits_as_undetermined():
    note = demo.scope_note(make_state(verdict={"c1": True}))
    assert "C1" in note.split("**Not met:**")[0] and "C7" in note.split("**Undetermined:**")[1]


@pytest.mark.parametrize("title,fallback,action,words", [
    ("cat # cat", "repair", "keep", "match"),
    ("cat # cat # car", "repair", "clean", "1 hashtag"),
    ("car", "repair", "repair", "similar"),
    ("car", "visual_only", "visual_only", "video alone"),
    ("", "repair", "repair", "no usable title"),
])
def test_reason_is_one_sentence_about_the_action(title, fallback, action, words):
    d = analyze(FRAMES_CAT, title, make_state(fallback)).decision
    text = demo.reason(d)
    assert d.action == action and words in text and text.count(". ") == 0 and text.endswith(".")


def test_reason_without_visual_signal():
    assert "no visual" in demo.reason(analyze(torch.empty(0, DIM), "car", STATE).decision)


@pytest.mark.parametrize("verdict", [None, {"combined": {"c1": True}}])
def test_scope_note_names_the_metric_the_recommender_and_rho(verdict):
    note = demo.scope_note(make_state(verdict=verdict))
    assert all(word in note for word in ("NDCG@20", "R1", "rho = 0.5", "rho = 0.1", "R2"))


def test_scope_note_says_ready_item_covers_are_ignored():
    note = demo.scope_note(STATE)
    assert "real cover features of ready items are ignored" in note and "differ from those of the measured R1" in note


GAP = {"gallery_size": 2000, "warm_size": 15376, "conditions": {
    "clean": {"no_guard": 0.0615, "full": 0.0621, "gallery": 0.0611},
    "spam_rare": {"no_guard": 0.056, "full": 0.058, "gallery": 0.05912}}}


def test_scope_note_shows_the_gallery_gap_numbers():
    note = demo.scope_note(make_state(gallery_gap=GAP))
    assert "15376" in note and "2000" in note and "cold validation" in note
    assert "| clean | 0.0615 | 0.0621 | 0.0611 | -0.0010 (-1.6%) |" in note
    assert "| spam_rare | 0.0560 | 0.0580 | 0.0591 | +0.0011 (+1.9%) |" in note
    assert "With the demo gallery the guard scores below no guard on (point estimates): clean." in note


def test_scope_note_says_when_the_gallery_guard_is_nowhere_below_no_guard():
    gap = {**GAP, "conditions": {"clean": {"no_guard": 0.05, "full": 0.06, "gallery": 0.055}}}
    assert "scores below no guard on (point estimates): none." in demo.scope_note(make_state(gallery_gap=gap))


@pytest.mark.parametrize("gap", [None, {}, [], {"conditions": 3}, {"conditions": {"clean": {"full": 0.1}}},
                                 {**GAP, "conditions": {}}])
def test_scope_note_says_when_the_gallery_gap_is_not_available(gap):
    note = demo.scope_note(make_state(gallery_gap=gap))
    assert "gallery gap is not measured" in note and "| clean |" not in note


def test_gallery_gap_shipped_next_to_the_state_is_loaded(tmp_path):
    save_state(STATE, tmp_path / "s.pt")
    assert load_state(tmp_path / "s.pt", encode).gallery_gap is None
    (tmp_path / "gallery_gap.json").write_text(json.dumps(GAP))
    assert load_state(tmp_path / "s.pt", encode).gallery_gap == GAP


def entry(comparison, cond, diff, passes, counts=True, rho=0.5, threshold=0.0, lo=None):
    return {"comparison": comparison, "cond": cond, "rho": rho, "metric": "ndcg", "mean_diff": diff,
            "lo": diff - 0.001 if lo is None else lo, "hi": diff + 0.001, "threshold": threshold, "passes": passes,
            "counts": counts}


def split_details(clean_diff, base, judged=("clickbait",)):
    raised = [entry("R1 no_guard share - R1 no_guard share_clean", c, 0.1 if c in judged else -0.04, c in judged,
                    counts=False, rho=0.1) for c in ("spam_popular", "spam_rare", "clickbait", "random_swap")]
    return {"c1": [entry("R1 guard - R1 no_guard", "clean", clean_diff, False, rho=0.0, threshold=-0.02 * base)],
            "c5": raised + [entry("R1 no_guard share - R1 guard share", c, 0.1, True, rho=0.1) for c in judged]}


COMBINED = {"c1": False, "c2": False, "c3": False, "c4": True, "c5": True, "c6": False, "c7": False}
VERDICT = {"combined": COMBINED,
           "splits": {"1": {**COMBINED, "c2": True, "c7": True}, "2": COMBINED},
           "details": {"1": split_details(-0.00735, 0.07), "2": split_details(-0.01001, 0.07)}}


def vis_row(split, cond, vs, lo, variant="guard", rho="0.1", rec="R1"):
    return {"split": split, "rec": rec, "variant": variant, "cond": cond, "rho": rho, "vs_no_guard": vs,
            "vs_no_guard_lo": lo}


VISIBILITY = [vis_row(s, c, vs, vs - 0.001) for s, values in (("1", (0.0187, 0.0083, -0.1485, 0.0538)),
                                                                ("2", (0.0310, 0.0297, -0.0766, 0.0723)))
              for c, vs in zip(("spam_popular", "spam_rare", "clickbait", "random_swap"), values)] + [
    vis_row("1", "spam_popular", "0.9", "0.9", variant="no_guard"), vis_row("1", "spam_rare", "0.9", "0.9", rho="0.5"),
    vis_row("1", "spam_rare", "0.9", "0.9", rec="R2")]


def line(note, key):
    return next(l for l in note.splitlines() if l.startswith(f"- {key},"))


def test_scope_note_gives_the_clean_loss_of_each_confirmation_split():
    note = demo.scope_note(make_state(verdict=VERDICT))
    assert "-10.5% (split 1)" in line(note, "C1") and "-14.3% (split 2)" in line(note, "C1")
    assert "NDCG@20" in line(note, "C1")


def test_scope_note_says_which_unmet_criteria_were_met_on_one_split():
    note = demo.scope_note(make_state(verdict=VERDICT))
    assert "Met on split 1 only." in line(note, "C2") and "Met on split 1 only." in line(note, "C7")
    assert "split" not in line(note, "C3") and "split" not in line(note, "C4")


def test_scope_note_qualifies_c5_by_the_attacks_it_was_judged_on():
    c5 = line(demo.scope_note(make_state(verdict=VERDICT, visibility=VISIBILITY)), "C5")
    assert "clickbait alone in both splits" in c5
    assert "the guard raised that share compared with no guard" in c5
    assert "spam_popular +1.9 / +3.1, spam_rare +0.8 / +3.0, random_swap +5.4 / +7.2" in c5
    assert "every 95% interval above 0" in c5 and "rho = 0.1, percentage points, split 1 / split 2)" in c5


@pytest.mark.parametrize("rows", [None, [], VISIBILITY[:2], [{"rec": "R1", "variant": "guard", "rho": "x"}],
                                  [{**r, "vs_no_guard": "nan"} for r in VISIBILITY]])
def test_scope_note_c5_caveat_without_shipped_visibility_numbers(rows):
    c5 = line(demo.scope_note(make_state(verdict=VERDICT, visibility=rows)), "C5")
    assert "clickbait alone" in c5 and "spam_popular, spam_rare and random_swap" in c5 and "not shipped" in c5


def test_scope_note_c5_caveat_when_every_attack_was_judged():
    every = ("spam_popular", "spam_rare", "clickbait", "random_swap")
    details = {s: split_details(-0.001, 0.07, every) for s in ("1", "2")}
    c5 = line(demo.scope_note(make_state(verdict={**VERDICT, "details": details}, visibility=VISIBILITY)), "C5")
    assert c5.endswith("which was spam_popular, spam_rare, clickbait and random_swap in both splits.")


def test_scope_note_c5_caveat_when_the_guard_lowers_the_share_or_the_splits_differ():
    details = {"1": split_details(-0.001, 0.07, ()), "2": split_details(-0.001, 0.07, ("clickbait", "spam_rare"))}
    lowered = [vis_row(s, c, -0.01, -0.02) for s in ("1", "2") for c in ("spam_popular", "random_swap")]
    c5 = line(demo.scope_note(make_state(verdict={**VERDICT, "details": details}, visibility=lowered)), "C5")
    assert "none in split 1; clickbait and spam_rare in split 2" in c5
    assert "the guard lowered that share" in c5 and "spam_popular -1.0 / -1.0, random_swap -1.0 / -1.0" in c5
    mixed = [vis_row("1", "spam_popular", 0.01, 0.0)] + lowered[1:]
    c5 = line(demo.scope_note(make_state(verdict={**VERDICT, "details": details}, visibility=mixed)), "C5")
    assert "the guard changed that share" in c5 and "spam_popular +1.0 / -1.0" in c5 and "interval" not in c5


@pytest.mark.parametrize("details", [None, {}, {"1": {"c1": "x"}}, {"1": {"c1": [{"comparison": "R1 guard - R1 "
                                                                                     "no_guard", "cond": "clean"}]}},
                                     {"1": {"c1": [entry("R1 guard - R1 no_guard", "clean", -0.1, False)]}}])
def test_scope_note_without_usable_details_claims_no_numbers(details):
    note = demo.scope_note(make_state(verdict={**VERDICT, "details": details}, gallery_gap=GAP))
    assert "(split 1)" not in note and "alone" not in note and "**Met:**" in note
    assert "not results of the confirmation" in note


def test_gallery_gap_is_labelled_as_tuning_pool_numbers_that_did_not_carry_over():
    note = demo.scope_note(make_state(verdict=VERDICT, gallery_gap=GAP))
    assert "tuning pool" in note and "split 0" in note
    assert ("did not carry over to the confirmation test pools: on clean data the guard searching all training "
            "videos was +1.0% against no guard here, but -10.5% (split 1) and -14.3% (split 2) there") in note
    small = {"1": split_details(-0.0007, 0.07), "2": split_details(0.0007, 0.07)}
    note = demo.scope_note(make_state(verdict={**VERDICT, "details": small}, gallery_gap=GAP))
    assert "carry over" not in note and "+1.0% against no guard here, and -1.0% (split 1) and +1.0% (split 2)" in note
    no_clean = {**GAP, "conditions": {"spam_rare": GAP["conditions"]["spam_rare"]}}
    assert "not results of the confirmation" in demo.scope_note(make_state(verdict=VERDICT, gallery_gap=no_clean))


def test_visibility_shipped_next_to_the_state_is_loaded(tmp_path):
    save_state(STATE, tmp_path / "s.pt")
    assert load_state(tmp_path / "s.pt", encode).visibility is None
    (tmp_path / "visibility.csv").write_text("split,cond,vs_no_guard\n1,clickbait,-0.1\n")
    assert load_state(tmp_path / "s.pt", encode).visibility == [{"split": "1", "cond": "clickbait",
                                                                  "vs_no_guard": "-0.1"}]
    (tmp_path / "visibility.csv").write_bytes(b"\xff\xfe\x00")
    assert load_state(tmp_path / "s.pt", encode).visibility is None


def test_loaded_state_bounds_the_text_cache_of_user_input(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "TEXT_CACHE_SIZE", 5)
    save_state(STATE, tmp_path / "s.pt")
    st = load_state(tmp_path / "s.pt", encode)
    for i in range(20):
        analyze(FRAMES_CAT, f"cat w{i} # dog{i} # cat", st)
    assert st.guard.text_cache.max_size == 5 and len(st.guard.text_cache) <= 5


def handlers(ui, block: str, event: str) -> list:
    return [f for f in ui.fns.values()
            if any(name == event and ui.blocks[i].get_block_name() == block for i, name in f.targets)]


@pytest.mark.parametrize("block,source", [("video", demo.VIDEO), ("image", demo.COVER)])
def test_uploading_selects_the_source_and_clears_the_title(tmp_path, block, source):
    ui = build_ui(STATE, fake_images, covers(tmp_path))
    [f] = [f for f in handlers(ui, block, "upload") if len(f.outputs) == 2]
    assert [o.get_block_name() for o in f.outputs] == ["radio", "textbox"]
    assert f.fn() == (source, "")


def test_going_back_to_ready_items_restores_the_title(tmp_path):
    ui = build_ui(STATE, fake_images, covers(tmp_path))
    [f] = handlers(ui, "radio", "input")
    assert f.fn(demo.READY, 7, "") == "cat # cat"
    assert f.fn(demo.VIDEO, 7, "typed") == "typed"


def fake_images(images):
    return torch.stack([basis("cat") for _ in images])


def covers(tmp_path):
    for name in [f"item_{k}" for k in (7, 9)] + [f"showcase_{r}" for r in range(12)]:
        (tmp_path / f"{name}.jpg").write_bytes(b"x")
    return lambda kind, key: str(tmp_path / f"{kind}_{key}.jpg")


def inspect(source, tmp_path, key=7, video=None, image=None, title="cat # cat # car"):
    return demo.inspect(STATE, fake_images, covers(tmp_path), source, key, video, image, title)


def test_inspect_ready_item_renders_every_panel_without_user_ids(tmp_path):
    decision, warnings, tags, frames, suggestions, before, after = inspect(demo.READY, tmp_path)
    assert "CLEAN" in decision and warnings == ""
    assert [row[0] for row in tags] == ["#cat", "#car"] and [row[2] for row in tags] == ["matches", "removed"]
    assert len(frames) == 3 and frames[0][0] == 1
    assert "#kitten" in suggestions
    assert len(before) == 8 and all("showcase_" in p for p in before + after)
    assert "user" not in (decision + suggestions).lower()


def test_inspect_truncates_an_oversized_title(tmp_path):
    out = inspect(demo.READY, tmp_path, title="cat " * 1000 + "# car")
    assert out[2] == []


def test_inspect_skips_missing_covers(tmp_path):
    out = demo.inspect(STATE, fake_images, None, demo.READY, 7, None, None, "cat")
    assert out[5] == [] and out[6] == []


def test_inspect_cover_image(tmp_path):
    from PIL import Image
    out = inspect(demo.COVER, tmp_path, image=Image.new("RGBA", (8, 8)))
    assert len(out[3]) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
def test_inspect_video(tmp_path):
    from tests.test_video import make_video
    make_video(tmp_path / "v.mp4", 2)
    assert len(inspect(demo.VIDEO, tmp_path, video=str(tmp_path / "v.mp4"))[3]) == 2


def test_unreadable_upload_becomes_a_gradio_error(tmp_path):
    import gradio as gr
    (tmp_path / "x.mp4").write_bytes(b"not a video")
    with pytest.raises(gr.Error, match="video"):
        inspect(demo.VIDEO, tmp_path, video=str(tmp_path / "x.mp4"))


@pytest.mark.parametrize("source,key", [(demo.VIDEO, 7), (demo.COVER, 7), (demo.READY, None), (demo.READY, 1234)])
def test_missing_input_becomes_a_gradio_error(tmp_path, source, key):
    import gradio as gr
    with pytest.raises(gr.Error):
        inspect(source, tmp_path, key=key)


@pytest.mark.parametrize("items", [None, {}])
def test_build_ui(tmp_path, items):
    import gradio as gr
    st = make_state() if items is None else replace(make_state(), items=items)
    assert isinstance(build_ui(st, fake_images, covers(tmp_path)), gr.Blocks)


def test_main_loads_the_space_directory_and_encodes_lazily(tmp_path, monkeypatch):
    import gradio as gr

    from crossmodal_guard import data
    save_state(STATE, tmp_path / "state.pt")
    loaded, seen = [], {}

    def fake_clip(device):
        loaded.append(device)
        return encode, fake_images

    def fake_build(state, encode_images, cover_path):
        seen.update(state=state, encode_images=encode_images, cover_path=cover_path)
        return gr.Blocks()

    monkeypatch.setattr(data, "clip_encoders", fake_clip)
    monkeypatch.setattr(demo, "build_ui", fake_build)
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kw: seen.update(launch=kw))
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)  # restored after the test
    uploads = tmp_path / ".gradio" / "uploads"
    (uploads / "abc").mkdir(parents=True)
    (uploads / "abc" / "left_by_an_earlier_run.mp4").write_bytes(b"x")
    demo.main(str(tmp_path))
    assert os.environ["GRADIO_TEMP_DIR"] == str(uploads.resolve()) and list(uploads.iterdir()) == []
    assert loaded == []
    assert seen["encode_images"]([1, 2]).shape == (2, DIM)
    assert analyze(FRAMES_CAT, "cat # car", seen["state"]).decision.action == "clean"
    assert loaded == ["cpu"]
    assert seen["cover_path"]("showcase", 3) == str(tmp_path / "covers" / "showcase_3.jpg")
    assert seen["launch"]["allowed_paths"] == [str(tmp_path / "covers")]
    assert seen["launch"]["max_file_size"] == demo.MAX_UPLOAD == "50mb"
    assert seen["state"].guard.text_cache.max_size == demo.TEXT_CACHE_SIZE


def stub_launch(monkeypatch) -> dict:
    """Let demo.main run without CLIP or a server; returns what it launched with (empty if it did not launch)."""
    import gradio as gr
    seen = {}
    monkeypatch.setattr(demo, "build_ui", lambda *args: gr.Blocks())
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kw: seen.update(kw, upload_folder=self.GRADIO_CACHE))
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)  # restored after the test
    return seen


def kept_file(uploads):
    uploads.mkdir(parents=True)
    (uploads / "keep.txt").write_text("x")
    return uploads / "keep.txt"


@pytest.mark.parametrize("link", [".gradio", ".gradio/uploads"])
@pytest.mark.parametrize("target", ["outside", "space/inside"])
def test_main_neither_deletes_nor_uploads_through_a_symlink(tmp_path, monkeypatch, link, target):
    space, target = tmp_path / "space", tmp_path / target
    space.mkdir()
    save_state(STATE, space / "state.pt")
    kept = kept_file(target / "uploads" if link == ".gradio" else target)
    (space / link).parent.mkdir(exist_ok=True)
    (space / link).symlink_to(target, target_is_directory=True)
    seen = stub_launch(monkeypatch)
    with pytest.raises(ValueError, match="symlink"):
        demo.main(str(space))
    assert kept.read_text() == "x" and list(kept.parent.iterdir()) == [kept]
    assert seen == {} and "GRADIO_TEMP_DIR" not in os.environ


@pytest.mark.parametrize("state", [None, b"not a state"])
def test_main_deletes_nothing_if_the_state_does_not_load(tmp_path, monkeypatch, state):
    if state is not None:
        (tmp_path / "state.pt").write_bytes(state)
    kept = kept_file(tmp_path / ".gradio" / "uploads")
    seen = stub_launch(monkeypatch)
    with pytest.raises(Exception):
        demo.main(str(tmp_path))
    assert kept.read_text() == "x" and seen == {}


def test_space_app_started_from_another_directory_uses_its_own_upload_folder(tmp_path, monkeypatch):
    space, other = tmp_path / "space", tmp_path / "other"
    space.mkdir()
    save_state(STATE, space / "state.pt")
    (space / "app.py").write_text(APP)
    kept = kept_file(other / ".gradio" / "uploads")
    old = kept_file(space / ".gradio" / "uploads")
    seen = stub_launch(monkeypatch)
    monkeypatch.chdir(other)
    runpy.run_path("../space/app.py", run_name="__main__")
    uploads = str((space / ".gradio" / "uploads").resolve())
    assert kept.read_text() == "x" and not old.exists()
    assert os.environ["GRADIO_TEMP_DIR"] == seen["upload_folder"] == uploads
    assert seen["allowed_paths"] == [str(space.resolve() / "covers")]
    assert seen["max_file_size"] == demo.MAX_UPLOAD


def test_ui_deletes_uploaded_files_on_a_schedule_and_at_restart(tmp_path):
    frequency, age = build_ui(STATE, fake_images, covers(tmp_path)).delete_cache
    assert frequency <= 3600 and age <= 3600
