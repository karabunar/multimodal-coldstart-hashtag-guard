"""Guard layer in front of a content-based recommender."""
import torch
import torch.nn.functional as F


class TextCache:
    """Unit-norm text embeddings, encoding each distinct string once."""

    def __init__(self, encode_fn):
        self.encode_fn, self._cache = encode_fn, {}

    def __call__(self, texts: list[str]) -> torch.Tensor:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot encode an empty string")
        new = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if new:
            self._cache.update(zip(new, F.normalize(self.encode_fn(new), dim=1)))
        return torch.stack([self._cache[t] for t in texts])
