from crossmodal_guard.tags import Title, join_title, parse_title, ranked_tags, tag_key


def test_parse_splits_body_and_tags():
    assert parse_title("nice duck # food # summer food") == Title("nice duck", ("food", "summer food"))

def test_long_segment_is_body_not_tag():
    t = parse_title("hi # a # one two three four five six seven")
    assert t == Title("hi one two three four five six seven", ("a",))
    assert parse_title("# one two three four five six").tags == ("one two three four five six",)

def test_empty_segments_produce_no_tags():
    assert parse_title("## # ") == Title("", ())
    assert parse_title("x #") == Title("x", ())

def test_join_roundtrip_and_empty():
    assert join_title("a b", ["c", "d e"]) == "a b # c # d e"
    assert join_title("", []) == ""

def test_ranked_tags_merges_spellings():
    titles = {0: "# King Glory # cat", 1: "# Kingglory", 2: "# King Glory"}
    assert tag_key("King Glory") == "kingglory"
    assert ranked_tags(titles, [0, 1, 2]) == ["King Glory", "cat"]
