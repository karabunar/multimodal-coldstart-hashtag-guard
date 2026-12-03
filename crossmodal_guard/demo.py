import torch

from crossmodal_guard.defense import alignment
from crossmodal_guard.evaluation import apply_condition


"""Gradio demo. `analyze` is the pure logic; `build_ui` only wires it to widgets."""


CORRUPTIONS = ["clean", "hashtag_spam", "clickbait", "random_swap", "drop_text", "drop_visual"]


def analyze(item_row, corruption, state, custom_title=None):
    """Conflict score, gate weights and top-10 audiences for one cold item: clean, corrupted, and after the repair.
    Repair = hard policy: if the hub-normalised alignment is below tau, the text is replaced by the precomputed
    text of the item's visually nearest warm items (state["repair"])."""
    feats, model, users, tau = state["feats"], state["model"], state["users"], state["tau"]
    ctx = state["ctx"]
    row = torch.tensor([item_row])
    all_rows = torch.arange(len(feats["text"]))  # swap/spam need a pool of cold items
    f, _ = apply_condition(corruption, 1.0, feats, all_rows, ctx, seed=0)
    f = {k: v.clone() for k, v in f.items()}
    if custom_title:
        f["text"][item_row] = torch.nn.functional.normalize(ctx["encode_text"]([custom_title]), dim=1)[0]
    s = alignment(f, row, state["mu"])
    repaired = bool(s.item() < tau and corruption not in ("drop_text", "drop_visual"))
    f_def = {k: v.clone() for k, v in f.items()}
    if repaired:
        f_def["text"][item_row] = state["repair"][item_row]

    def audience(ft):
        emb, w = model.item_embed(ft, row)
        return model.score(users, emb)[:, 0].topk(10).indices.tolist(), w[0].tolist()

    recs_clean, _ = audience(feats)
    recs_bad, w_before = audience(f)
    recs_def, w_after = audience(f_def)
    ov = lambda a: len(set(a) & set(recs_clean)) / 10
    return {"score": s.item(), "tau": tau, "repaired": repaired, "weights_before": w_before, "weights_after": w_after,
            "recs_clean": recs_clean, "recs_corrupted": recs_bad, "recs_defended": recs_def,
            "overlap_corrupted": ov(recs_bad), "overlap_defended": ov(recs_def)}


def save_state(state, path):
    """Persist everything the Space needs: demo-item features, model weights, tau, hub mean, repair texts, prototype, tags, users, titles."""
    ctx = state["ctx"]
    torch.save({"feats": state["feats"], "model": state["model"].state_dict(), "modalities": state["model"].modalities,
                "dim": state["model"].user_proj.out_features, "tau": state["tau"], "mu": state["mu"], "repair": state["repair"],
                "users": state["users"],
                "prototype": ctx["prototype"], "tags": ctx["tags"], "titles": state["titles"]}, path)


def load_state(path, encode_text):
    from crossmodal_guard.model import Recommender
    d = torch.load(path)
    model = Recommender(d["modalities"], d["feats"]["text"].shape[1], d["dim"])
    model.load_state_dict(d["model"])
    ctx = dict(titles_by_row=d["titles"], tags=d["tags"], prototype=d["prototype"], encode_text=encode_text)
    return dict(feats=d["feats"], model=model.eval(), ctx=ctx, tau=d["tau"], mu=d["mu"], repair=d["repair"], users=d["users"]), d["titles"]


def main(space_dir="."):
    """Entry point used by the Space's app.py: lazy CLIP text encoder on CPU, covers from covers/<row>.jpg."""
    import os
    from crossmodal_guard.data import clip_encoders
    enc = {}

    def encode_text(texts):
        enc.setdefault("fn", clip_encoders("cpu")[0])
        return enc["fn"](texts)

    state, titles = load_state(os.path.join(space_dir, "state.pt"), encode_text)
    build_ui(state, titles, lambda r: os.path.join(space_dir, "covers", f"{r}.jpg")).launch()


def build_ui(state, titles, cover_path=None):
    """titles: {row: title}; cover_path: optional fn(row) -> image path."""
    import gradio as gr

    names = ["text", "cover", "frames"]

    def run(item, corruption, custom_title):
        r = analyze(int(item.split(":")[0]), corruption, state, custom_title or None)
        weights = lambda w: {n: float(x) for n, x in zip(names, w)}
        verdict = "CONFLICT: text replaced by the text of visually similar items" if r["repaired"] else "consistent"
        text = (f"alignment {r['score']:.3f} vs tau {r['tau']:.3f} -> {verdict}\n"
                f"audience overlap with clean top-10: corrupted {r['overlap_corrupted']:.1f}, "
                f"defended {r['overlap_defended']:.1f}\n"
                f"top-10 users clean {r['recs_clean']}\ncorrupted {r['recs_corrupted']}\ndefended {r['recs_defended']}")
        img = cover_path(int(item.split(":")[0])) if cover_path else None
        return img, text, weights(r["weights_before"]), weights(r["weights_after"])

    choices = [f"{r}: {t[:70]}" for r, t in titles.items()]
    with gr.Blocks(title="Cross-modal conflict inspector") as ui:
        gr.Markdown("# Cross-modal Conflict Inspector\n"
                    "Cold-start item: pick an item, corrupt its text, see the conflict score and the repair policy.\n\n"
                    "**What this shows.** A new video has no interaction history, so a recommender relies on its title and cover. "
                    "If the title contradicts the visuals (hashtag spam, clickbait, a random title), the recommendations degrade. "
                    "The *conflict score* is the CLIP similarity between the title and the video frames, corrected for generic titles. "
                    "When it falls below a threshold, the title is replaced by the average title of visually similar videos.\n\n"
                    "**How to read it.** Compare the top-10 audiences before corruption, after corruption, and after repair. "
                    "The repair helped on clickbait and random-swap titles, not on hashtag spam, and it costs some accuracy on clean items.")
        item = gr.Dropdown(choices, value=choices[0], label="Cold item")
        cor = gr.Dropdown(CORRUPTIONS, value="clickbait", label="Corruption")
        custom = gr.Textbox(label="Or type a custom title (encoded live with CLIP)")
        go = gr.Button("Analyze")
        img, info = gr.Image(label="Cover"), gr.Textbox(label="Conflict check", lines=6)
        before, after = gr.Label(label="Gate weights (naive): how much the model trusts each modality, sums to 100%"), gr.Label(label="Gate weights (after repair): the text is replaced, not down-weighted, so text % may barely change")
        go.click(run, [item, cor, custom], [img, info, before, after])
    return ui
