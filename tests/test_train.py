import torch

from microlens_robustness.models.recommender import Recommender
from microlens_robustness.models.train import rank_scores, train

CFG = {"epochs": 15, "lr": 0.01, "batch_size": 32}


def toy(n_per=20, n_cl=3, d=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.nn.functional.normalize(torch.randn(n_cl, d, generator=g), dim=1)
    x = centers.repeat_interleave(n_per, 0) + 0.1 * torch.randn(n_cl * n_per, d, generator=g)
    cl = torch.arange(n_cl).repeat_interleave(n_per)
    ids = list(range(100, 100 + n_cl * n_per))
    ex = []
    for c in range(n_cl):
        pool = [ids[i] for i in range(len(ids)) if cl[i] == c]
        for s in range(40):
            h = [pool[(s + k) % n_per] for k in range(3)]
            ex.append((h, pool[(s + 7) % n_per] if pool[(s + 7) % n_per] not in h else pool[(s + 11) % n_per]))
    return {"text": x}, {i: r for r, i in enumerate(ids)}, ex, cl


def test_loss_decreases_and_is_deterministic():
    feats, id2row, ex, _ = toy()
    torch.manual_seed(0)
    l1 = train(Recommender(["text"], 12, 8), feats, ex, id2row, CFG, seed=0)
    torch.manual_seed(0)
    l2 = train(Recommender(["text"], 12, 8), feats, ex, id2row, CFG, seed=0)
    assert l1[-1] < l1[0] and l1 == l2


def test_rank_scores_shape_and_prefers_same_cluster():
    feats, id2row, ex, cl = toy()
    m = Recommender(["text"], 12, 8)
    train(m, feats, ex, id2row, CFG, seed=0)
    hist = [[100, 101, 102]]  # cluster 0 items
    s = rank_scores(m, feats, id2row, hist, torch.arange(60))
    assert s.shape == (1, 60)
    assert s[0, :20].mean() > s[0, 20:].mean()
