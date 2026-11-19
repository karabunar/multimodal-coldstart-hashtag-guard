import torch

from microlens_robustness.perturbation.corrupt import (clickbait, drop_modality, hashtag_spam, make_prototype,
                                                       popular_tags, random_swap)


def base():
    torch.manual_seed(0)
    return {"text": torch.nn.functional.normalize(torch.randn(20, 6), dim=1), "cover": torch.randn(20, 6)}


ROWS = torch.arange(10, 20)


def fake_encode(texts):
    return torch.stack([torch.full((6,), float(len(t))) for t in texts])


def test_rho_zero_corrupts_nothing_and_rho_one_everything():
    f = base()
    for fn in (lambda r: clickbait(f, ROWS, torch.ones(6), r, 0), lambda r: random_swap(f, ROWS, r, 0),
               lambda r: drop_modality(f, ROWS, "text", r, 0)):
        f0, m0 = fn(0.0)
        assert not m0.any() and torch.equal(f0["text"], f["text"])
        _, m1 = fn(1.0)
        assert torch.equal(m1.nonzero().flatten(), ROWS)


def test_only_cold_rows_change_and_input_unchanged():
    f = base()
    orig = f["text"].clone()
    f2, m = clickbait(f, ROWS, torch.ones(6), 0.5, 0)
    assert torch.equal(f["text"], orig)
    assert torch.equal(f2["text"][:10], orig[:10]) and m[:10].sum() == 0 and m.sum() == 5


def test_drop_zeroes_only_that_key():
    f = base()
    f2, m = drop_modality(f, ROWS, "cover", 1.0, 0)
    assert torch.all(f2["cover"][ROWS] == 0) and torch.equal(f2["text"], f["text"])


def test_random_swap_uses_another_cold_rows_text():
    f = base()
    f2, m = random_swap(f, ROWS, 1.0, 0)
    for r in ROWS.tolist():
        donor = [d for d in ROWS.tolist() if torch.equal(f2["text"][r], f["text"][d])]
        assert donor and donor[0] != r


def test_tags_from_warm_titles_only_and_spam_with_empty_title():
    titles = {0: "a # funny # cat", 1: "b # funny", 2: "c # secret", 3: ""}
    assert popular_tags(titles, [0, 1], top=5)[0] == "funny"
    assert "secret" not in popular_tags(titles, [0, 1], top=5)
    f = {"text": torch.zeros(4, 6)}
    f2, m = hashtag_spam(f, torch.tensor([2, 3]), titles, ["funny", "cat"], fake_encode, 1.0, 0, k=2)
    assert m.sum() == 2 and f2["text"][3].abs().sum() > 0


def test_prototype_is_mean_of_top_viewed_warm_texts():
    f = base()
    p = make_prototype(f, [0, 1, 2], {0: 5, 1: 100, 2: 90}, top=2)
    expect = torch.nn.functional.normalize(f["text"][[1, 2]].mean(0), dim=0)
    assert torch.allclose(p, expect, atol=1e-6)
