from microlens_robustness.data.loaders import build_index, load_pairs, load_titles, load_views


def test_load_pairs(tmp_path):
    p = tmp_path / "p.tsv"
    p.write_text("1\t5 3 9\n2\t4\n")
    assert load_pairs(str(p)) == [[5, 3, 9], [4]]


def test_load_titles_handles_quoted_comma(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text('item,title\n1,"a, b # tag"\n2,plain\n')
    assert load_titles(str(p)) == {1: "a, b # tag", 2: "plain"}


def test_load_views(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text("2\t20\t100\n")
    assert load_views(str(p)) == {2: (20, 100)}


def test_build_index_sorts_and_maps():
    ids, id2row = build_index({9: "a", 3: "b", 5: "c"})
    assert ids == [3, 5, 9] and id2row == {3: 0, 5: 1, 9: 2}
