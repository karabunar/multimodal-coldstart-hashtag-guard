import json
from dataclasses import replace

import pytest
import torch

from crossmodal_guard.demo import analyze, load_state
from crossmodal_guard.gallery import sample_gallery
from crossmodal_guard.guard import Guard
from crossmodal_guard.space import Sizes, build_state, check_bundle, cover_keys, most_seen, write_bundle
from tests.fakes import DIM, encode
from tests.test_experiment import INPUTS, PARAMS, SPLIT, trained

SIZES = Sizes(gallery=20, showcase=10, items=5, users=15)


def frames_of(ids):
    return {i: INPUTS.feats["frames"][INPUTS.id2row[i]].repeat(2, 1) for i in ids}


def build(inputs=INPUTS, sizes=SIZES):
    return build_state(inputs, SPLIT, trained()[0]["fusion"], PARAMS, "{}", frames_of, sizes)


def test_most_seen_ranks_warm_items_by_interactions_then_id():
    histories = [[3, 1, 2], [2, 3], [3, 9, 9, 9], [1]]
    assert most_seen(histories, {1, 2, 3}, 3) == [3, 1, 2]
    assert most_seen(histories, {1, 2}, 5) == [1, 2]


def test_ready_items_are_cold_test_items_with_their_titles():
    state, _ = build()
    assert len(state.items) == 5 and set(state.items) <= SPLIT.test
    for i, item in state.items.items():
        assert item["title"] == INPUTS.titles_by_row[INPUTS.id2row[i]] and item["frames"].shape == (2, DIM)


def test_gallery_is_the_seeded_warm_sample_and_the_guard_is_calibrated_on_all_warm_items():
    state, _ = build()
    rows = sample_gallery(SPLIT.warm_rows, 20, 0)
    full = Guard.calibrate(PARAMS, INPUTS.feats, SPLIT.warm_rows, INPUTS.titles_by_row, INPUTS.text_cache)
    assert torch.equal(state.gallery_visual, INPUTS.feats["frames"][rows])
    assert torch.equal(state.guard.pool_text, INPUTS.feats["text"][rows])
    assert torch.equal(state.guard.mu, full.mu)
    assert (state.guard.tag_tau, state.guard.title_tau) == (full.tag_tau, full.title_tau)
    assert [len(t) >= 2 for t in state.gallery_tags] == [True] * 20


def test_showcase_is_the_most_seen_warm_items_and_users_are_cut_to_it():
    state, showcase = build()
    assert sorted(showcase) == sorted(most_seen(INPUTS.histories, SPLIT.warm, 10)) and state.showcase_size == 10
    assert len(state.users) == len(state.user_histories) == 15
    assert all(h and len(set(h)) == len(h) and set(h) <= set(range(10)) for h in state.user_histories)


def test_showcase_rows_are_in_item_id_order_and_histories_follow_the_rows():
    state, showcase = build(sizes=replace(SIZES, users=80))
    assert showcase == sorted(most_seen(INPUTS.histories, SPLIT.warm, 10))
    named = sorted(tuple(sorted(showcase[r] for r in h)) for h in state.user_histories)
    real = sorted(tuple(sorted(set(h) & set(showcase))) for h in INPUTS.histories if set(h) & set(showcase))
    assert named == real


def with_titles(changes: dict):
    """INPUTS with other titles for the gallery positions in `changes`; also returns the gallery rows."""
    rows = sample_gallery(SPLIT.warm_rows, 20, 0).tolist()
    titles = {**INPUTS.titles_by_row, **{rows[pos]: title for pos, title in changes.items()}}
    return replace(INPUTS, titles_by_row=titles), rows


def test_gallery_videos_whose_hashtags_would_spell_out_a_warm_title_ship_none():
    inputs, rows = with_titles({0: "# cat # secret clip", 1: "#Cat#SecretTwo", 2: "my own words # dog",
                                3: "# Dog"})  # row 2's only hashtag is the whole title of row 3
    state, _ = build(inputs)
    assert state.gallery_tags[:4] == [(), (), (), ()]
    assert all(len(t) >= 2 for t in state.gallery_tags[4:])
    assert torch.equal(state.gallery_visual, INPUTS.feats["frames"][rows])  # repair pool: unchanged
    assert torch.equal(state.guard.pool_text, INPUTS.feats["text"][rows])


@pytest.mark.parametrize("body", ["...", "!? _ -"])
def test_gallery_titles_without_letters_or_digits_in_the_body_ship_no_hashtags(body):
    inputs, _ = with_titles({0: f"{body} # cat # dog", 1: "7 # cat # dog", 2: "猫 # cat # dog"})
    state, _ = build(inputs)
    assert state.gallery_tags[:3] == [(), ("cat", "dog"), ("cat", "dog")]


def test_user_embeddings_come_from_the_whole_warm_history():
    state, showcase = build(sizes=replace(SIZES, users=80))
    model = trained()[0]["fusion"]
    from crossmodal_guard.model import user_matrix
    all_users = user_matrix(model, INPUTS.feats, INPUTS.id2row,
                            [[i for i in h if i in SPLIT.warm] for h in INPUTS.histories
                             if set(h) & set(showcase)]).cpu()
    assert len(state.users) == len(all_users)
    assert all((all_users - u).abs().sum(1).min() < 1e-5 for u in state.users)


def test_cover_keys_are_ready_items_and_showcase_rows():
    state, showcase = build()
    keys = cover_keys(state, showcase)
    assert keys == {**{f"item_{i}": i for i in state.items}, **{f"showcase_{r}": i for r, i in enumerate(showcase)}}


@pytest.fixture
def bundle(tmp_path):
    state, showcase = build()
    package = tmp_path / "pkg"
    (package / "__pycache__").mkdir(parents=True)
    (package / "demo.py").write_text("x = 1\n")
    (package / "__pycache__" / "demo.pyc").write_bytes(b"x")
    results = tmp_path / "results"
    (results / "confirm").mkdir(parents=True)
    (results / "gallery_gap.json").write_text("{}")
    covers = dict.fromkeys(cover_keys(state, showcase), b"jpg")
    return state, covers, package, results, tmp_path / "space"


def files(out):
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def warm_titles(inputs=INPUTS):
    return [inputs.titles_by_row[r] for r in SPLIT.warm_rows.tolist()]


def test_write_bundle_writes_exactly_the_space_files(bundle):
    state, covers, package, results, out = bundle
    write_bundle(state, out, covers, package, results)
    expected = {"app.py", "README.md", "requirements.txt", "packages.txt", "state.pt", "gallery_gap.json",
                "crossmodal_guard/demo.py", *(f"covers/{name}.jpg" for name in covers)}
    assert set(files(out)) == expected
    assert (out / "packages.txt").read_text() == "ffmpeg\n"
    assert "gradio<6" in (out / "requirements.txt").read_text() and "pytest" not in (out / "requirements.txt").read_text()
    readme = (out / "README.md").read_text()
    assert readme.startswith("---\n") and "app_file: app.py" in readme and "academic" in readme
    assert "titles" in readme and "MicroLens" in readme
    loaded = load_state(out / "state.pt", encode)
    assert loaded.showcase_size == 10 and analyze(next(iter(loaded.items.values()))["frames"], "cat", loaded).before


def test_write_bundle_copies_the_verdict_only_when_it_exists(bundle):
    state, covers, package, results, out = bundle
    (results / "confirm" / "verdict.json").write_text(json.dumps({"combined": {"c1": True}}))
    write_bundle(state, out, covers, package, results)
    assert load_state(out / "state.pt", encode).verdict == {"combined": {"c1": True}}
    (results / "confirm" / "verdict.json").unlink()
    write_bundle(state, out, covers, package, results)
    assert not (out / "verdict.json").exists()  # no stale verdict


def test_write_bundle_copies_the_visibility_table_only_when_it_exists(bundle):
    state, covers, package, results, out = bundle
    (results / "confirm" / "visibility.csv").write_text("split,cond\n1,clickbait\n")
    write_bundle(state, out, covers, package, results)
    assert load_state(out / "state.pt", encode).visibility == [{"split": "1", "cond": "clickbait"}]
    assert check_bundle(out, warm_titles(), 15)["visibility"] is True
    (results / "confirm" / "visibility.csv").unlink()
    write_bundle(state, out, covers, package, results)
    assert not (out / "visibility.csv").exists() and check_bundle(out, warm_titles(), 15)["visibility"] is False


def test_write_bundle_replaces_an_old_bundle_and_deletes_nothing_else(bundle):
    state, covers, package, results, out = bundle
    (out / "covers").mkdir(parents=True)
    (out / "covers" / "0.jpg").write_bytes(b"old")
    (out / ".git").mkdir()
    (out / ".git" / "HEAD").write_text("ref")
    (out / "notes.txt").write_text("mine")
    outside = out.parent / "keep"
    outside.mkdir()
    (outside / "f").write_text("f")
    (out / "crossmodal_guard").symlink_to(outside, target_is_directory=True)
    write_bundle(state, out, covers, package, results)
    assert not (out / "covers" / "0.jpg").exists() and (out / ".git" / "HEAD").exists()
    assert (out / "notes.txt").read_text() == "mine" and (outside / "f").exists()


def test_write_bundle_refuses_a_symlinked_output_directory(bundle):
    state, covers, package, results, out = bundle
    target = out.parent / "elsewhere"
    target.mkdir()
    (target / "state.pt").write_text("precious")
    out.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        write_bundle(state, out, covers, package, results)
    assert (target / "state.pt").read_text() == "precious"


def test_write_bundle_needs_the_gallery_gap(bundle):
    state, covers, package, results, out = bundle
    (results / "gallery_gap.json").unlink()
    with pytest.raises(FileNotFoundError, match="gallery_gap"):
        write_bundle(state, out, covers, package, results)
    assert not out.exists()


def written(bundle):
    state, covers, package, results, out = bundle
    write_bundle(state, out, covers, package, results)
    return state, out


def test_check_bundle_summarises_a_clean_bundle(bundle):
    state, out = written(bundle)
    s = check_bundle(out, warm_titles(), 15)
    assert (s["items"], s["gallery"], s["showcase"], s["users"], s["covers"]) == (5, 20, 10, 15, 15)
    assert s["bytes"] > 0 and s["files"] == len(files(out)) and s["ready_titles_also_warm"] == 0
    assert s["gallery_tags_equal_to_a_warm_title"] == 0


@pytest.mark.parametrize("spoil,message", [
    (lambda out: torch.save({**torch.load(out / "state.pt"), "extra": warm_titles()[0]}, out / "state.pt"), "keys"),
    (lambda out: spoil_state(out, "guard", "template", warm_titles()[0]), "warm title"),
    (lambda out: (out / "README.md").write_text("see " + "x " * 20), "warm title"),
    (lambda out: (out / "visibility.csv").write_text("cond\n" + "x " * 20), "warm title"),
    (lambda out: (out / "covers" / "showcase_99.jpg").write_bytes(b"x"), "cover"),
    (lambda out: (out / "clip.mp4").write_bytes(b"x"), "unexpected"),
    (lambda out: spoil_state(out, "gallery_tags", 0, ("Cat", "bigdog")), "spell out"),  # "# cat # Big Dog"
])
def test_check_bundle_rejects_leaks(bundle, spoil, message):
    _, out = written(bundle)
    spoil(out)
    titles = warm_titles() + ["x " * 20, "# cat # Big Dog"]
    with pytest.raises(ValueError, match=message):
        check_bundle(out, titles, 15)


def spoil_state(out, section, key, value):
    d = torch.load(out / "state.pt")
    d[section][key] = value
    torch.save(d, out / "state.pt")


def test_check_bundle_limits_the_number_of_covers(bundle):
    _, out = written(bundle)
    with pytest.raises(ValueError, match="cover"):
        check_bundle(out, warm_titles(), 14)


def test_check_bundle_ignores_local_run_leftovers(bundle):
    _, out = written(bundle)
    (out / "crossmodal_guard" / "__pycache__").mkdir()
    (out / "crossmodal_guard" / "__pycache__" / "demo.cpython-313.pyc").write_bytes(b"x")
    assert check_bundle(out, warm_titles(), 15)["files"] == len(files(out)) - 1
