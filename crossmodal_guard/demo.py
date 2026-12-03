"""Gradio demo of the guard layer. `analyze` is the logic; `inspect` formats it and `build_ui` wires the widgets."""
import json
import os
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data
from .guard import Decision, Guard, GuardParams, TextCache
from .model import Recommender
from .tags import join_title, parse_title, ranked_tags, tag_key
from .video import VideoError, extract_frames

TOP_USERS = 50
N_SHOWN = 8  # showcase videos in the before/after galleries
N_NEIGHBOURS, N_SUGGESTIONS = 20, 5
MAX_TITLE_CHARS = 1000
TURKISH = frozenset("çğıöşüÇĞİÖŞÜ")
READY, VIDEO, COVER = "Ready item", "Uploaded video", "Cover image"
ITEM_KEYS = ("title", "frames")  # the only fields of a ready item that are saved

CRITERIA = {  # judged by criteria.judge
    "c1": "clean data: NDCG@20 loses at most 2% against no guard",
    "c2": "popular-hashtag spam: beats full-title repair, random tag removal and shuffled scores",
    "c3": "rare-hashtag spam: beats full-title repair, dropping all tags, random tag removal and shuffled scores",
    "c4": "clickbait and swapped titles: beats no guard",
    "c5": "attacks that raise exposure: attacked videos take a smaller share of top-20 lists than with no guard",
    "c6": "second recommender (content kNN): beats no guard on all four corrupted conditions",
    "c7": "average of clean and corrupted data: beats the frames-only model and dropping all tags",
}


@dataclass(frozen=True)
class DemoState:
    """Everything the demo needs. Warm videos appear only as embeddings and hashtags (gallery) or as rows of
    `showcase_feats` (shown by cover)."""
    guard: Guard  # its neighbour pool is the gallery
    model: Recommender
    users: torch.Tensor  # [U, dim] user embeddings
    user_histories: list[list[int]]  # one list per user, showcase rows only
    showcase_feats: dict  # modality -> [S, d]
    gallery_visual: torch.Tensor  # [G, d]
    gallery_tags: list[tuple[str, ...]]  # one tuple per gallery row
    items: dict[int, dict]  # ready items: key -> {"title": str, "frames": [F, d]}
    verdict: dict | None = None  # contents of the verdict.json shipped next to the state

    def __post_init__(self):
        pool = self.guard.pool_visual
        if (pool.shape != self.gallery_visual.shape or not torch.equal(pool, self.gallery_visual)
                or not len(pool) == len(self.guard.pool_text) == len(self.gallery_tags)):
            raise ValueError("the guard's neighbour pool must be the gallery, one tag tuple per gallery row")
        size = len(next(iter(self.showcase_feats.values())))
        rows = (r for h in self.user_histories for r in h)
        if len(self.user_histories) != len(self.users) or any(not 0 <= r < size for r in rows):
            raise ValueError("user_histories needs one list of showcase rows per user")


@dataclass(frozen=True)
class Report:
    decision: Decision
    frame_scores: list[float]  # original title against each frame; zeros for an empty title
    suggestions: list[str]  # hashtags of visually similar gallery videos that the title lacks
    before: list[int]  # showcase rows next to which the video lands with its original text
    after: list[int]  # ... and with the guard's text
    warnings: list[str]


@torch.no_grad()
def analyze(frame_embs: torch.Tensor, title: str, state: DemoState) -> Report:
    """Run the guard on one video given its frame embeddings [F, d] and its title (free, untrusted text)."""
    title = unicodedata.normalize("NFC", title or "").strip()
    dim = state.gallery_visual.shape[1]
    frames = F.normalize(frame_embs.float(), dim=1)
    visual = data.pool_frames(list(frames), dim)
    text = state.guard.text_cache([title])[0].float() if title else torch.zeros(dim)
    decision = state.guard.check(title, text, visual)
    return Report(
        decision=decision,
        frame_scores=[state.guard.score_text(text[None], f).item() for f in frames],
        suggestions=_suggest(visual, title, state),
        before=audience(item_embedding(state.model, visual, text, True), state),
        after=audience(item_embedding(state.model, visual, decision.text, decision.text_present), state),
        warnings=_warnings(title, visual))


@torch.no_grad()
def item_embedding(model: Recommender, visual: torch.Tensor, text: torch.Tensor, present: bool) -> torch.Tensor:
    """The recommender's embedding of one new video. The pooled frames stand in for every visual modality; an
    absent text is zeroed and gets gate weight 0, as in recommenders.GatedFusion."""
    feats = {m: (text if m == "text" else visual)[None] for m in model.modalities}
    if not present and "text" in feats:
        feats["text"] = torch.zeros_like(feats["text"])
    scale = None if present else torch.zeros(1)
    return model.item_embed(feats, torch.tensor([0]), text_scale=scale)[0][0]


@torch.no_grad()
def audience(item_emb: torch.Tensor, state: DemoState) -> list[int]:
    """The showcase rows found in most histories of the 50 users who score the item highest (ties: lower row)."""
    scores = state.users @ item_emb.reshape(-1).to(state.users)
    top = torch.argsort(scores, descending=True, stable=True)[:TOP_USERS]
    counts = Counter(row for user in top.tolist() for row in set(state.user_histories[user]))
    return sorted(counts, key=lambda row: (-counts[row], row))[:N_SHOWN]


def _suggest(visual: torch.Tensor, title: str, state: DemoState) -> list[str]:
    if not visual.any():
        return []
    sims = F.normalize(state.gallery_visual, dim=1) @ visual.to(state.gallery_visual)
    nearest = sims.topk(min(N_NEIGHBOURS, len(sims))).indices.tolist()
    ranked = ranked_tags({r: join_title("", state.gallery_tags[r]) for r in nearest}, nearest)
    used = {tag_key(t) for t in parse_title(title).tags}
    return [t for t in ranked if tag_key(t) not in used][:N_SUGGESTIONS]


def _warnings(title: str, visual: torch.Tensor) -> list[str]:
    out = []
    if not title:
        out.append("The title is empty, so there is no text to judge.")
    if TURKISH & set(title):
        out.append("This title contains Turkish characters. The text encoder and the training titles are English "
                   "only, so results for other languages are unreliable.")
    if not visual.any():
        out.append("There is no visual signal for this video, so nothing can be checked.")
    return out


def reason(decision: Decision) -> str:
    """One sentence saying why the guard took its action."""
    if decision.action == "keep":
        if decision.title_score is None:
            return "Kept: there is no visual signal to compare the title against."
        return "Kept: the title and its hashtags match the video."
    if decision.action == "clean":
        n = sum(t.dropped for t in decision.tags)
        return f"Cleaned: removed {n} hashtag{'s' * (n != 1)} that did not match the video, and the rest matches."
    why = "no usable title text is left" if decision.title_score is None else "the title does not match the video"
    if decision.action == "repair":
        return f"Repaired: {why}, so the average text of visually similar gallery videos is used instead."
    return f"Text removed: {why}, so the recommender gets the video alone."


def scope_note(state: DemoState) -> str:
    """What was measured, what was not met, and where the demo differs from the measured method."""
    verdict = state.verdict if isinstance(state.verdict, dict) else {}
    verdict = verdict.get("combined", verdict)
    if isinstance(verdict, dict) and any(k in verdict for k in CRITERIA):
        groups = {"Met": [], "Not met": [], "Undetermined": []}
        for key, text in CRITERIA.items():
            value = verdict.get(key)
            name = "Met" if value is True else "Not met" if value is False else "Undetermined"
            groups[name].append(f"- {key.upper()}, {text}")
        results = "Pre-registered criteria on the two confirmation splits:\n\n" + "\n\n".join(
            f"**{name}:**\n\n" + ("\n".join(lines) or "- none") for name, lines in groups.items())
    else:
        results = ("Results of the pre-registered criteria are pending: no confirmation verdict is shipped with "
                   "this demo, so no success is claimed.")
    return ("## Scope\n\n" + results + "\n\n"
            "**Limits of this demo**\n\n"
            f"- Repair text and tag suggestions come from a gallery of {len(state.gallery_tags)} videos, an "
            "approximation of the measured method, which searches all training videos.\n"
            "- The pooled frames (or the uploaded cover) stand in for both the cover and the frames of a video.\n"
            "- English only: the text encoder and the training titles are English.\n"
            "- The before/after galleries show a limited showcase of training videos, not a real feed.")


def inspect(state: DemoState, encode_images, cover_path, source: str, key, video, image, title: str) -> tuple:
    """Widget values for one click: decision, warnings, tag rows, frame rows, suggestions, before and after covers.
    Raises gr.Error for a missing or unreadable input."""
    import gradio as gr

    if source == VIDEO:
        if not video:
            raise gr.Error("Upload a video first.")
        try:
            frames = encode_images(extract_frames(video))
        except VideoError as e:
            raise gr.Error(f"Video problem: {e}.") from e
    elif source == COVER:
        if image is None:
            raise gr.Error("Upload a cover image first.")
        frames = encode_images([image.convert("RGB")])
    else:
        if key not in state.items:
            raise gr.Error("Choose a ready item first.")
        frames = state.items[key]["frames"]
    report = analyze(frames, (title or "")[:MAX_TITLE_CHARS], state)  # the widget limit is client side only
    d = report.decision
    summary = f"{d.action.upper()}\n{reason(d)}"
    if d.title_score is not None:
        summary += f"\nTitle score {d.title_score:.3f}, threshold {state.guard.title_tau:.3f}"
    return (summary,
            "\n".join(report.warnings),
            [[f"#{t.tag}", round(t.score, 3), "removed" if t.dropped else "matches"] for t in d.tags],
            [[i, round(s, 3)] for i, s in enumerate(report.frame_scores, 1)],
            " ".join(f"#{t}" for t in report.suggestions),
            _covers(cover_path, "showcase", report.before),
            _covers(cover_path, "showcase", report.after))


def _covers(cover_path, kind: str, keys) -> list[str]:
    paths = [cover_path(kind, k) for k in keys] if cover_path else []
    return [p for p in paths if p and os.path.isfile(p)]


def build_ui(state: DemoState, encode_images, cover_path=None):
    """encode_images: list of PIL images -> [F, d]. cover_path: optional fn(kind, key) -> image path, with kind
    "item" (key of state.items) or "showcase" (showcase row)."""
    import gradio as gr

    def preview(key):
        found = _covers(cover_path, "item", [key])
        return state.items.get(key, {}).get("title", ""), found[0] if found else None

    choices = [(f"{n}. {item['title'][:70] or '(no title)'}", key) for n, (key, item) in
               enumerate(state.items.items(), 1)]
    first = choices[0][1] if choices else None
    first_title, first_cover = preview(first)

    with gr.Blocks(title="Hashtag guard for video recommenders") as ui:
        gr.Markdown("# Hashtag guard for video recommenders\n"
                    "A new video has no watch history, so a recommender leans on its title and visuals. The guard "
                    "checks every hashtag against the video, removes those that do not match, and replaces or drops "
                    "a title that still does not match. Pick a ready item or upload your own, edit the title, and "
                    "analyze.")
        with gr.Row():
            with gr.Column():
                source = gr.Radio([READY, VIDEO, COVER], value=READY, label="Source")
                item = gr.Dropdown(choices, value=first, label="Ready item")
                item_cover = gr.Image(value=first_cover, label="Cover of the ready item", interactive=False,
                                      height=200)
                video = gr.Video(label="Upload a video (up to 5 frames, one per second)", sources=["upload"])
                image = gr.Image(label="Or upload a cover image", type="pil", sources=["upload"], height=200)
                title = gr.Textbox(value=first_title, label="Title with #hashtags (English)",
                                   max_length=MAX_TITLE_CHARS)
                go = gr.Button("Analyze", variant="primary")
            with gr.Column():
                decision = gr.Textbox(label="Decision", lines=3)
                warnings = gr.Textbox(label="Warnings", lines=2)
                tags = gr.Dataframe(headers=["hashtag", "score", "status"], label="Hashtags", interactive=False)
                frames = gr.Dataframe(headers=["frame", "title similarity"], label="Original title against each frame",
                                      interactive=False)
                suggestions = gr.Textbox(label="Hashtags used by visually similar videos")
        gr.Markdown("## Whose feed it lands in\nCovers of the videos most often watched by the 50 people whose taste "
                    "matches this video best: with its original text, and with the text the guard passes on.")
        before = gr.Gallery(label="Before the guard", columns=N_SHOWN // 2, height="auto")
        after = gr.Gallery(label="After the guard", columns=N_SHOWN // 2, height="auto")
        gr.Markdown(scope_note(state))

        item.change(preview, item, [title, item_cover])
        item.input(lambda: READY, None, source)
        video.upload(lambda: VIDEO, None, source)
        image.upload(lambda: COVER, None, source)
        go.click(lambda *values: inspect(state, encode_images, cover_path, *values),
                 [source, item, video, image, title],
                 [decision, warnings, tags, frames, suggestions, before, after])
    return ui


def save_state(state: DemoState, path) -> None:
    """Persist the demo data and nothing else: calibration numbers, gallery embeddings and hashtags, showcase
    features, ready items, model, users and their showcase histories. The text cache is not saved. Tensors are
    copied so that a slice never carries the rest of the tensor it was cut from."""
    own = lambda t: t.detach().cpu().clone()
    guard, model = state.guard, state.model
    torch.save({
        "guard": {"params": asdict(guard.params), "mu": own(guard.mu), "tag_tau": float(guard.tag_tau),
                  "title_tau": float(guard.title_tau), "warm_scores": own(guard.warm_scores),
                  "pool_text": own(guard.pool_text), "template": guard.template},
        "model": {"modalities": list(model.modalities), "dim": model.user_proj.out_features,
                  "weights": {k: own(v) for k, v in model.state_dict().items()}},
        "users": own(state.users),
        "user_histories": [[int(r) for r in h] for h in state.user_histories],
        "showcase_feats": {k: own(v) for k, v in state.showcase_feats.items()},
        "gallery_visual": own(state.gallery_visual),
        "gallery_tags": [tuple(t) for t in state.gallery_tags],
        "items": {k: {"title": str(v["title"]), "frames": own(v["frames"])} for k, v in state.items.items()},
    }, path)


def load_state(path, encode_text) -> DemoState:
    """Read a saved state, with a fresh text cache over `encode_text` and the verdict.json beside `path`, if any."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    g, m = d["guard"], d["model"]
    guard = Guard(GuardParams(**g["params"]), g["mu"], g["tag_tau"], g["title_tau"], g["warm_scores"],
                  d["gallery_visual"], g["pool_text"], TextCache(encode_text), g["template"])
    model = Recommender(m["modalities"], d["gallery_visual"].shape[1], m["dim"])
    model.load_state_dict(m["weights"])
    return DemoState(guard, model.eval(), d["users"], d["user_histories"], d["showcase_feats"], d["gallery_visual"],
                     d["gallery_tags"], {k: {n: v[n] for n in ITEM_KEYS} for k, v in d["items"].items()},
                     _read_verdict(Path(path).with_name("verdict.json")))


def _read_verdict(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def main(space_dir="."):
    """Entry point of the Space's app.py: state.pt, optional verdict.json and covers/{item,showcase}_<key>.jpg in
    `space_dir`; CLIP is loaded on CPU at the first request that needs it."""
    clip = lru_cache(maxsize=1)(lambda: data.clip_encoders("cpu"))
    state = load_state(os.path.join(space_dir, "state.pt"), lambda texts: clip()[0](texts))
    covers = os.path.join(space_dir, "covers")
    ui = build_ui(state, lambda images: clip()[1](images),
                  lambda kind, key: os.path.join(covers, f"{kind}_{key}.jpg"))
    ui.launch(allowed_paths=[covers])
