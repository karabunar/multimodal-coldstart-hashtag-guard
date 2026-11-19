import torch

from microlens_robustness.data.features import encode_in_batches, load_feats, pool_frames, save_feats


def fake_encoder(xs):
    return torch.stack([torch.full((4,), float(len(x))) for x in xs])


def test_encode_in_batches_normalised_and_ordered():
    out = encode_in_batches(["a", "bb", "", "cccc", "d"], fake_encoder, bs=2)
    assert out.shape == (5, 4)
    assert torch.allclose(out.norm(dim=1)[[0, 1, 3, 4]], torch.ones(4))
    assert torch.equal(out[2], torch.zeros(4))  # empty title: zero vector, no NaN


def test_pool_frames_unit_norm_and_empty_is_zero():
    f = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
    assert abs(pool_frames(list(f)).norm().item() - 1) < 1e-5
    assert torch.equal(pool_frames([], dim=8), torch.zeros(8))


def test_save_load_roundtrip(tmp_path):
    feats = {"text": torch.randn(3, 4), "cover": torch.randn(3, 4)}
    save_feats(feats, [10, 20, 30], str(tmp_path))
    f2, ids = load_feats(str(tmp_path))
    assert ids == [10, 20, 30] and torch.equal(f2["text"], feats["text"])
