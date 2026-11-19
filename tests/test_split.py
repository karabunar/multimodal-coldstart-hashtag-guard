from microlens_robustness.data.split import eval_examples, split_items, train_examples


def test_split_disjoint_cover_and_deterministic():
    ids = list(range(1000))
    warm, val, test = split_items(ids, 0.2, 0)
    assert warm | val | test == set(ids)
    assert not (warm & val) and not (warm & test) and not (val & test)
    assert len(val) == len(test) == 100
    assert split_items(ids, 0.2, 0) == (warm, val, test)
    assert split_items(ids, 0.2, 1)[2] != test


def test_train_examples_prefixes():
    assert train_examples([[1, 2, 3]], {1, 2, 3}) == [([1], 2), ([1, 2], 3)]


def test_train_examples_exclude_cold_and_target_not_in_history():
    ex = train_examples([[1, 9, 2, 3]], {1, 2, 3})
    assert all(9 not in h and t != 9 for h, t in ex)
    assert all(t not in h for h, t in ex)


def test_empty_warm_history_users_skipped():
    assert train_examples([[9, 8]], {1}) == []
    assert eval_examples([[9, 8]], {1}, {9, 8}) == []


def test_eval_examples_history_and_targets():
    ex = eval_examples([[1, 9, 2, 8], [1, 2]], {1, 2}, {9, 8})
    assert ex == [([1, 2], {9, 8})]
