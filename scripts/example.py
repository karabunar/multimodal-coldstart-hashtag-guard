"""Small runnable example of the guard: no dataset, no model download, a few seconds on CPU.
Usage, from the repository root: python scripts/example.py

CLIP is replaced by a toy encoder (one axis per word of a tiny vocabulary) and the thresholds are set by hand, so the
numbers mean nothing; the decision rule is the real one (crossmodal_guard.guard.Guard). Real runs calibrate the
thresholds on training videos (Guard.calibrate) and encode with CLIP, see README."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossmodal_guard.guard import Guard, GuardParams, TextCache

WORDS = ["cat", "dog", "car", "food"]
DIM = len(WORDS) + 1  # the last axis stands for every other word


def axis(word: str) -> torch.Tensor:
    return torch.eye(DIM)[WORDS.index(word) if word in WORDS else DIM - 1]


def encode(texts) -> torch.Tensor:
    return torch.stack([sum((axis(w) for w in t.lower().replace("#", " ").split()), torch.zeros(DIM)) for t in texts])


def main() -> None:
    gallery = torch.stack([axis(w) for w in WORDS])  # one training video per subject: its frames and its text
    guard = Guard(GuardParams(tag_pct=30, title_pct=40, fallback="repair", k=1), mu=gallery.mean(0), tag_tau=0.0,
                  title_tau=0.2, warm_scores=torch.empty(0), pool_visual=gallery, pool_text=gallery,
                  text_cache=TextCache(encode))
    video = axis("cat")  # what the frames of the new video show
    print("New video: its frames show a cat.\n")
    for title in ("my cat # cat", "my cat # cat # car", "fast car # car"):
        text = guard.text_cache([title])[0]
        decision = guard.check(title, text, video)
        print(f"title: {title}")
        for tag in decision.tags:
            print(f"  # {tag.tag}  {'removed' if tag.dropped else 'kept'}  (score {tag.score:+.2f})")
        print(f"decision: {decision.action}")
        if decision.action == "repair":
            closest = WORDS[int(decision.text[:len(WORDS)].argmax())]
            print(f"  the text is replaced by that of the most similar training video: '{closest}'")
        print()


if __name__ == "__main__":
    main()
