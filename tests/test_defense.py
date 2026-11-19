import torch

from microlens_robustness.defense.alignment import adaptive_tau, alignment
from microlens_robustness.defense.controls import calibrate_constant, constant_scale, random_gate_scale, shuffled_scale
from microlens_robustness.defense.policy import hard_fallback, soft_scale


def test_alignment_cosine_and_zero_text_no_nan():
    e = torch.eye(3)
    f = {"text": e.clone(), "frames": e.clone(), "cover": e.clone()}
    f["text"][2] = 0
    f["frames"][1] = e[0]
    s = alignment(f)
    assert s[0] == 1.0 and s[1] == 0.0 and s[2] == 0.0 and not torch.isnan(s).any()


def test_alignment_falls_back_to_cover_when_frames_missing():
    f = {"text": torch.tensor([[1.0, 0]]), "frames": torch.zeros(1, 2), "cover": torch.tensor([[1.0, 0]])}
    assert alignment(f)[0] == 1.0


def test_alignment_rows_subset():
    f = {"text": torch.eye(3), "frames": torch.eye(3), "cover": torch.eye(3)}
    assert alignment(f, torch.tensor([2])).shape == (1,)


def test_adaptive_tau_is_percentile():
    s = torch.arange(101.0)
    assert abs(adaptive_tau(s, 10.0) - 10.0) < 1e-4


def test_soft_scale_monotone_and_bounded():
    sc = soft_scale(torch.tensor([-0.1, 0.0, 0.1]), tau=0.0)
    assert 0 < sc[0] < sc[1] < sc[2] < 1


def test_hard_fallback_replaces_only_low_alignment_rows():
    f = {"text": torch.tensor([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]]),
         "frames": torch.tensor([[1.0, 0], [1.0, 0], [1.0, 0], [0, 1.0]]), "cover": torch.zeros(4, 2)}
    rows, warm = torch.tensor([0, 1]), [2, 3]
    s = torch.tensor([1.0, 0.0])
    out = hard_fallback(f, rows, s, tau=0.5, warm_rows=warm, k=1)
    assert torch.equal(out["text"][0], f["text"][0])  # fine row untouched
    assert torch.allclose(out["text"][1], torch.tensor([1.0, 0]))  # nearest warm by frames is row 2
    assert torch.equal(f["text"][1], torch.tensor([0, 1.0]))  # input not mutated


def test_controls():
    s = torch.rand(100)
    real = soft_scale(s, 0.3)
    sh = shuffled_scale(s, 0.3, 0.05, seed=0)
    assert torch.allclose(sh.sort().values, real.sort().values) and not torch.equal(sh, real)
    assert torch.all(constant_scale(5, 0.7) == 0.7)
    assert abs(calibrate_constant(real) - real.mean().item()) < 1e-6
    rg = random_gate_scale(0.2, 100, 0.1, seed=0)
    assert (rg == 0.1).sum() == 20 and (rg == 1.0).sum() == 80


def test_random_gate_is_independent_of_the_corruption_stream():
    from microlens_robustness.perturbation.corrupt import _choose
    n, seed = 1000, 3
    corrupted = torch.zeros(n, dtype=torch.bool)
    corrupted[_choose(torch.arange(n), 0.5, seed)] = True
    fired = random_gate_scale(0.5, n, 0.1, seed) < 1
    precision = (fired & corrupted).sum().item() / fired.sum().item()
    assert 0.4 < precision < 0.6  # a random gate hits corrupted items at about rho, not always


def test_matched_gate_value_preserves_mean_attenuation():
    from microlens_robustness.defense.controls import matched_gate_value
    real = torch.tensor([1.0, 1.0, 1.0, 0.2])
    v = matched_gate_value(real, fire_rate=0.25)
    assert abs(v - 0.2) < 1e-6
    gate = random_gate_scale(0.25, 400, v, seed=0)
    assert abs(gate.mean().item() - real.mean().item()) < 1e-3
    assert matched_gate_value(torch.zeros(4), 0.25) == 0.0  # clipped at 0
    assert matched_gate_value(real, 0.0) == 1.0


def test_alignment_without_frames_key_uses_cover():
    f = {"text": torch.tensor([[1.0, 0]]), "cover": torch.tensor([[1.0, 0]])}
    assert alignment(f)[0] == 1.0
