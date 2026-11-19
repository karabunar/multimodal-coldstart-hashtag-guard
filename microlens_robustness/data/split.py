import random


def split_items(ids, cold_frac=0.2, seed=0):
    """Return (warm, cold_val, cold_test); the cold half is split evenly."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    half = int(len(ids) * cold_frac / 2)
    return set(ids[2 * half:]), set(ids[:half]), set(ids[half:2 * half])


def train_examples(histories, warm):
    """(history, positive) pairs: every prefix of a user's warm items predicts the next one."""
    out = []
    for h in histories:
        w = [i for i in h if i in warm]
        out += [(w[:k], w[k]) for k in range(1, len(w))]
    return out


def eval_examples(histories, warm, cold):
    """(warm history, cold targets) per user; users missing either side are skipped."""
    out = []
    for h in histories:
        w = [i for i in h if i in warm]
        t = {i for i in h if i in cold}
        if w and t:
            out.append((w, t))
    return out
