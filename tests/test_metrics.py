import math

import numpy as np
import torch

from microlens_robustness.evaluation.metrics import auroc, bootstrap_ci, paired_bootstrap, rank_metrics


def test_rank_metrics_hand_computed():
    m = rank_metrics(torch.tensor([[0.9, 0.1, 0.5]]), [{2}], ks=(1, 2))
    assert m["mrr"][0] == 0.5
    assert m["recall@1"][0] == 0 and m["recall@2"][0] == 1
    assert math.isclose(m["ndcg@2"][0], 1 / math.log2(3))


def test_rank_metrics_two_targets_perfect():
    m = rank_metrics(torch.tensor([[0.9, 0.8, 0.1]]), [{0, 1}], ks=(2,))
    assert m["recall@2"][0] == 1 and math.isclose(m["ndcg@2"][0], 1.0)


def test_k_larger_than_candidates_does_not_crash():
    m = rank_metrics(torch.tensor([[0.3, 0.2]]), [{1}], ks=(50,))
    assert m["recall@50"][0] == 1


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = bootstrap_ci(np.arange(100.0), n=200, seed=0)
    assert lo <= mean <= hi and math.isclose(mean, 49.5)


def test_paired_bootstrap_identical_contains_zero_and_shifted_does_not():
    a = np.random.default_rng(0).random(200)
    _, lo, hi = paired_bootstrap(a, a, n=200, seed=0)
    assert lo <= 0 <= hi
    d, lo, hi = paired_bootstrap(a + 1, a, n=200, seed=0)
    assert lo > 0 and math.isclose(d, 1.0)


def test_auroc_perfect_detector():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
