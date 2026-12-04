"""Gradio demo of the guard layer. `analyze` is the logic; `inspect` formats it and `build_ui` wires the widgets."""
import csv
import json
import math
import os
import shutil
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data
from .criteria import CLEAN_TOLERANCE, VISIBILITY_RHO
from .guard import Decision, Guard, GuardParams, TextCache
from .model import Recommender
from .tags import join_title, parse_title, ranked_tags, tag_key
from .video import VideoError, extract_frames

TOP_USERS = 50
N_SHOWN = 8  # showcase videos in the before/after galleries
N_NEIGHBOURS, N_SUGGESTIONS = 20, 5
MAX_TITLE_CHARS = 1000
TEXT_CACHE_SIZE = 4096  # embeddings of typed titles and hashtags kept in memory (most recently used)
MAX_UPLOAD = "50mb"
DELETE_CACHE = (3600, 3600)  # every hour, delete uploads older than an hour (and all of them at a clean shutdown)
UPLOADS = Path(".gradio") / "uploads"  # Gradio's upload folder, in the Space directory
TURKISH = frozenset("çğıöşüÇĞİÖŞÜ")
READY, VIDEO, COVER = "Ready item", "Uploaded video", "Cover image"
MEASURE = ("Success is measured as NDCG@20 on R1, the gated-fusion recommender used here, with a corrupted share "
           "rho = 0.5 of the new videos. C5 instead reads the attacked videos' share of top-20 lists at rho = 0.1, and "
           "C6 uses R2, a content-kNN recommender.")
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
    """Everything the demo needs. Warm videos appear only as embeddings and hashtags (gallery) or as showcase
    rows, of which only the number is held here (they are shown by cover)."""
    guard: Guard  # its neighbour pool is the gallery
    model: Recommender
    users: torch.Tensor  # [U, dim] user embeddings
    user_histories: list[list[int]]  # one list per user, showcase rows only
    showcase_size: int  # showcase rows are 0..showcase_size-1
    gallery_visual: torch.Tensor  # [G, d]
    gallery_tags: list[tuple[str, ...]]  # one tuple per gallery row
    items: dict[int, dict]  # ready items: key -> {"title": str, "frames": [F, d]}
    verdict: dict | None = None  # contents of the verdict.json shipped next to the state
    gallery_gap: dict | None = None  # contents of the gallery_gap.json shipped next to the state
    visibility: list[dict] | None = None  # rows of the visibility.csv shipped next to the state

    def __post_init__(self):
        pool = self.guard.pool_visual
        if (pool.shape != self.gallery_visual.shape or not torch.equal(pool, self.gallery_visual)
                or not len(pool) == len(self.guard.pool_text) == len(self.gallery_tags)):
            raise ValueError("the guard's neighbour pool must be the gallery, one tag tuple per gallery row")
        rows = (r for h in self.user_histories for r in h)
        if len(self.user_histories) != len(self.users) or any(not 0 <= r < self.showcase_size for r in rows):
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
    shipped = state.verdict if isinstance(state.verdict, dict) else {}
    verdict = shipped.get("combined", shipped)
    clean = _clean_change(shipped.get("details"))
    if isinstance(verdict, dict) and any(k in verdict for k in CRITERIA):
        splits = shipped.get("splits") if isinstance(shipped.get("splits"), dict) else {}
        notes = {"c1": (f"Measured change of R1's NDCG@20 on clean data, guard against no guard: "
                        f"{_by_split(clean)}." if clean else ""),
                 "c5": _c5_caveat(shipped.get("details"), state.visibility)}
        groups = {"Met": [], "Not met": [], "Undetermined": []}
        for key, text in CRITERIA.items():
            value = verdict.get(key)
            name = "Met" if value is True else "Not met" if value is False else "Undetermined"
            met_in = [str(s) for s, v in splits.items() if isinstance(v, dict) and v.get(key) is True]
            partly = f"Met on split {' and '.join(met_in)} only." if met_in and value is not True else ""
            groups[name].append(" ".join(filter(None, [f"- {key.upper()}, {text}.", notes.get(key), partly])))
        results = ("Pre-registered criteria on the two confirmation splits (a criterion is met only if it is met on "
                   "both):\n\n" + "\n\n".join(f"**{name}:**\n\n" + ("\n".join(lines) or "- none")
                                             for name, lines in groups.items()))
    else:
        results = ("Results of the pre-registered criteria are pending: no confirmation verdict is shipped with "
                   "this demo, so no success is claimed.")
    return ("## Scope\n\n" + MEASURE + "\n\n" + results + "\n\n"
            "**Limits of this demo**\n\n"
            f"- Repair text and tag suggestions come from a gallery of {len(state.gallery_tags)} videos, an "
            "approximation of the measured method, which searches all training videos.\n"
            "- The pooled frames (or the uploaded cover) stand in for both the cover and the frames of a video. The "
            "real cover features of ready items are ignored, so the audiences shown differ from those of the "
            "measured R1.\n"
            "- English only: the text encoder and the training titles are English.\n"
            "- The before/after galleries show a limited showcase of training videos, not a real feed.\n\n"
            + _gap_note(state.gallery_gap, clean))


def _clean_change(details) -> dict[str, float]:
    """Split -> relative change of R1's clean NDCG@20 with the guard against no guard, read from the c1 details of
    verdict.json (whose threshold is -CLEAN_TOLERANCE times no guard's mean); {} if they are missing or unusable."""
    out = {}
    try:
        for split, criteria in details.items():
            for e in criteria["c1"]:
                if e["comparison"] == "R1 guard - R1 no_guard" and e["cond"] == "clean":
                    out[str(split)] = -CLEAN_TOLERANCE * e["mean_diff"] / e["threshold"]
    except (KeyError, TypeError, AttributeError, ZeroDivisionError):
        return {}
    return out


def _by_split(change: dict[str, float]) -> str:
    return " and ".join(f"{v:+.1%} (split {s})" for s, v in change.items())


def _listed(names) -> str:
    names = list(names)
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names)


def _c5_caveat(details, visibility) -> str:
    """Which attacks c5 was judged on (from the verdict details) and, for the other attacks, how the guard changed
    the attacked videos' share of top-20 lists against no guard (from visibility.csv); "" without details."""
    try:
        judged = {str(s): list(dict.fromkeys(e["cond"] for e in c["c5"] if e["counts"])) for s, c in details.items()}
        attacks = list(dict.fromkeys(e["cond"] for c in details.values() for e in c["c5"]))
    except (KeyError, TypeError, AttributeError):
        return ""
    if not judged:
        return ""
    sets = list(judged.values())
    if all(s == sets[0] for s in sets):
        which = (f"{_listed(sets[0]) or 'none'}{' alone' * (len(sets[0]) == 1)} in "
                 f"{'both splits' if len(sets) == 2 else 'every split'}")
    else:
        which = "; ".join(f"{_listed(j) or 'none'} in split {s}" for s, j in judged.items())
    note = (f"Caveat: C5 is judged only on attacks that raise the attacked videos' share under no guard, which was "
            f"{which}.")
    others = [a for a in attacks if not any(a in j for j in sets)]
    if not others:
        return note
    change = _share_change(visibility, list(judged), others)
    if change is None:
        return f"{note} The guard's effect on that share in {_listed(others)} is not shipped with this demo."
    diffs = [d for d, _, _ in change.values()]
    verb = "raised" if all(d > 0 for d in diffs) else "lowered" if all(d < 0 for d in diffs) else "changed"
    sure = ((verb == "raised" and all(lo is not None and lo > 0 for _, lo, _ in change.values()))
            or (verb == "lowered" and all(hi is not None and hi < 0 for _, _, hi in change.values())))
    points = ", ".join(f"{a} " + " / ".join(f"{100 * change[(s, a)][0]:+.1f}" for s in judged) for a in others)
    return (f"{note} In the other attacks the guard {verb} that share compared with no guard (rho = "
            f"{VISIBILITY_RHO}, percentage points, split {' / split '.join(judged)}): {points}"
            + (f"; every 95% interval {'above' if verb == 'raised' else 'below'} 0" if sure else "") + ".")


def _share_change(rows, splits: list[str], attacks: list[str]) -> dict | None:
    """(split, attack) -> (guard minus no guard share, interval low, interval high) of R1 at VISIBILITY_RHO, from the
    rows of visibility.csv; None if any cell is missing or unreadable."""
    found = {}
    try:
        for r in rows:
            if (r["rec"], r["variant"]) == ("R1", "guard") and float(r["rho"]) == VISIBILITY_RHO:
                found[(str(r["split"]), r["cond"])] = tuple(_number(r.get(k)) for k in
                                                            ("vs_no_guard", "vs_no_guard_lo", "vs_no_guard_hi"))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    cells = [(s, a) for s in splits for a in attacks]
    if any(found.get(c, (None,))[0] is None for c in cells):
        return None
    return {c: found[c] for c in cells}


def _number(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _gap_note(gap, clean: dict[str, float]) -> str:
    """The measured cost of searching the gallery instead of all training videos, on the tuning pool, set against
    the clean change on the confirmation splits."""
    try:
        rows = [f"| {name} | {c['no_guard']:.4f} | {c['full']:.4f} | {c['gallery']:.4f} | "
                f"{c['gallery'] - c['full']:+.4f} ({(c['gallery'] - c['full']) / c['full']:+.1%}) |"
                for name, c in gap["conditions"].items()]
        worse = ", ".join(name for name, c in gap["conditions"].items() if c["gallery"] < c["no_guard"])
        head = (f"**Gallery gap, measured once on the tuning pool:** NDCG@20 of the guard on R1, cold validation "
                f"items of split 0 (the items the guard was tuned on, not the confirmation test items), mean of 3 "
                f"training seeds, rho = 0.5 (clean: nothing corrupted), with repair searching all "
                f"{int(gap['warm_size'])} training videos or a gallery of {int(gap['gallery_size'])}. It covers only "
                f"the smaller gallery, not the pooled frames standing in for the cover.")
    except (KeyError, TypeError, ValueError, AttributeError, ZeroDivisionError):
        rows = []
    if not rows:
        return "The gallery gap is not measured for this build."
    try:
        tuned = gap["conditions"]["clean"]["full"] / gap["conditions"]["clean"]["no_guard"] - 1
    except (KeyError, TypeError, ZeroDivisionError):
        tuned = None
    if clean and tuned is not None:
        lost = tuned >= -CLEAN_TOLERANCE and any(v < -CLEAN_TOLERANCE for v in clean.values())
        transfer = ((f"These tuning-pool numbers did not carry over to the confirmation test pools: on clean data "
                     f"the guard searching all training videos was {tuned:+.1%} against no guard here, but "
                     f"{_by_split(clean)} there (C1).") if lost else
                    (f"On clean data the guard searching all training videos was {tuned:+.1%} against no guard "
                     f"here, and {_by_split(clean)} on the confirmation test pools (C1)."))
    else:
        transfer = "These are tuning-pool numbers, not results of the confirmation splits."
    return "\n".join([head, "", "| condition | no guard | guard, all training videos | guard, demo gallery | "
                      "gallery minus all |", "|---|---|---|---|---|", *rows, "",
                      f"With the demo gallery the guard scores below no guard on (point estimates): "
                      f"{worse or 'none'}.", "", transfer])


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

    def restore(source, key, title):
        return preview(key)[0] if source == READY else title

    choices = [(f"{n}. {item['title'][:70] or '(no title)'}", key) for n, (key, item) in
               enumerate(state.items.items(), 1)]
    first = choices[0][1] if choices else None
    first_title, first_cover = preview(first)

    with gr.Blocks(title="Hashtag guard for video recommenders", delete_cache=DELETE_CACHE) as ui:
        gr.Markdown("# Hashtag guard for video recommenders\n"
                    "A new video has no watch history, so a recommender leans on its title and visuals. The guard "
                    "checks every hashtag against the video, removes those that do not match, and replaces or drops "
                    "a title that still does not match. Pick a ready item or upload your own, edit the title, and "
                    "analyze.")
        with gr.Row():
            with gr.Column():
                source = gr.Radio([READY, VIDEO, COVER], value=READY, label="Source")
                item = gr.Dropdown(choices, value=first, label="Ready item")
                item_cover = gr.Image(value=first_cover, interactive=False, height=200,
                                      label="Cover of the ready item (for display; the model sees its frames only)")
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
        video.upload(lambda: (VIDEO, ""), None, [source, title])  # the ready item's title is not the upload's
        image.upload(lambda: (COVER, ""), None, [source, title])
        source.input(restore, [source, item, title], title)
        go.click(lambda *values: inspect(state, encode_images, cover_path, *values),
                 [source, item, video, image, title],
                 [decision, warnings, tags, frames, suggestions, before, after])
    return ui


def save_state(state: DemoState, path) -> None:
    """Persist the demo data and nothing else: calibration numbers, gallery embeddings and hashtags, the showcase
    size, ready items, model, users and their showcase histories. The text cache and the warm score values are not
    saved. Tensors are copied so that a slice never carries the rest of the tensor it was cut from."""
    own = lambda t: t.detach().cpu().clone()
    guard, model = state.guard, state.model
    torch.save({
        "guard": {"params": asdict(guard.params), "mu": own(guard.mu), "tag_tau": float(guard.tag_tau),
                  "title_tau": float(guard.title_tau),
                  "pool_text": own(guard.pool_text), "template": guard.template},
        "model": {"modalities": list(model.modalities), "dim": model.user_proj.out_features,
                  "weights": {k: own(v) for k, v in model.state_dict().items()}},
        "users": own(state.users),
        "user_histories": [[int(r) for r in h] for h in state.user_histories],
        "showcase_size": int(state.showcase_size),
        "gallery_visual": own(state.gallery_visual),
        "gallery_tags": [tuple(t) for t in state.gallery_tags],
        "items": {k: {"title": str(v["title"]), "frames": own(v["frames"])} for k, v in state.items.items()},
    }, path)


def load_state(path, encode_text) -> DemoState:
    """Read a saved state, with a fresh text cache over `encode_text` (bounded: it holds user input) and the
    verdict.json, gallery_gap.json and visibility.csv beside `path`, if any."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    g, m = d["guard"], d["model"]
    guard = Guard(GuardParams(**g["params"]), g["mu"], g["tag_tau"], g["title_tau"], torch.empty(0),
                  d["gallery_visual"], g["pool_text"], TextCache(encode_text, TEXT_CACHE_SIZE), g["template"])
    model = Recommender(m["modalities"], d["gallery_visual"].shape[1], m["dim"])
    model.load_state_dict(m["weights"])
    return DemoState(guard, model.eval(), d["users"], d["user_histories"], d["showcase_size"], d["gallery_visual"],
                     d["gallery_tags"], {k: {n: v[n] for n in ITEM_KEYS} for k, v in d["items"].items()},
                     _read_json(Path(path).with_name("verdict.json")),
                     _read_json(Path(path).with_name("gallery_gap.json")),
                     _read_csv(Path(path).with_name("visibility.csv")))


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _read_csv(path: Path) -> list[dict] | None:
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (OSError, ValueError, csv.Error):
        return None


def empty_uploads(space_dir) -> Path:
    """Make UPLOADS under `space_dir` an empty folder and return its resolved path. ValueError, with nothing deleted,
    if .gradio or the upload folder is a symlink: it would be emptied, and uploads written, somewhere else."""
    uploads = Path(space_dir) / UPLOADS
    resolved = Path(space_dir).resolve() / UPLOADS
    if uploads.is_symlink() or uploads.resolve() != resolved:
        raise ValueError(f"{uploads} is or lies behind a symlink: refusing to launch. Remove the symlink first.")
    shutil.rmtree(resolved, ignore_errors=True)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def main(space_dir):
    """Entry point of the Space's app.py, which passes its own directory as `space_dir`: state.pt, optional
    verdict.json, gallery_gap.json and visibility.csv, and covers/{item,showcase}_<key>.jpg there; CLIP is loaded on
    CPU at the first request that needs it. Uploads are limited to MAX_UPLOAD each and kept in UPLOADS under
    `space_dir`, which is emptied at every launch once the state has loaded (a killed server never gets to delete its
    uploads) and, while the server runs, as DELETE_CACHE says."""
    clip = lru_cache(maxsize=1)(lambda: data.clip_encoders("cpu"))
    state = load_state(os.path.join(space_dir, "state.pt"), lambda texts: clip()[0](texts))
    os.environ["GRADIO_TEMP_DIR"] = str(empty_uploads(space_dir))  # read by Gradio when the UI is built and launched
    covers = os.path.join(space_dir, "covers")
    ui = build_ui(state, lambda images: clip()[1](images),
                  lambda kind, key: os.path.join(covers, f"{kind}_{key}.jpg"))
    ui.launch(allowed_paths=[covers], max_file_size=MAX_UPLOAD)
