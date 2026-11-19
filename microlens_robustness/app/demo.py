"""Gradio demo. `analyze` is the pure logic; `build_ui` only wires it to widgets."""
import torch

from microlens_robustness.defense.alignment import alignment
from microlens_robustness.defense.policy import soft_scale
from microlens_robustness.evaluation.runner import apply_condition

CORRUPTIONS = ["clean", "hashtag_spam", "clickbait", "random_swap", "drop_text", "drop_visual"]


def analyze(item_row, corruption, state, custom_title=None, custom_image=None):
    """Conflict score, gate weights and top-10 audiences for one cold item, before/after the policy."""
    feats, model, users, tau = state["feats"], state["model"], state["users"], state["tau"]
    ctx = state["ctx"]
    row = torch.tensor([item_row])
    all_rows = torch.arange(len(feats["text"]))  # swap/spam need a pool of cold items
    f, _ = apply_condition(corruption, 1.0, feats, all_rows, ctx, seed=0)
    f = {k: v.clone() for k, v in f.items()}
    if custom_title:
        f["text"][item_row] = torch.nn.functional.normalize(ctx["encode_text"]([custom_title]), dim=1)[0]
    if custom_image is not None:
        f["cover"][item_row] = f["frames"][item_row] = torch.nn.functional.normalize(custom_image, dim=-1).flatten()
    s = alignment(f, row)
    scale = soft_scale(s, tau, state.get("temp", 0.01)) if corruption not in ("drop_text", "drop_visual") else None

    def audience(ft, sc):
        emb, w = model.item_embed(ft, row, sc)
        return model.score(users, emb)[:, 0].topk(10).indices.tolist(), w[0].tolist()

    recs_clean, _ = audience(feats, None)
    recs_bad, w_before = audience(f, None)
    recs_def, w_after = audience(f, scale)
    ov = lambda a: len(set(a) & set(recs_clean)) / 10
    return {"score": s.item(), "tau": tau, "weights_before": w_before, "weights_after": w_after,
            "recs_clean": recs_clean, "recs_corrupted": recs_bad, "recs_defended": recs_def,
            "overlap_corrupted": ov(recs_bad), "overlap_defended": ov(recs_def)}


def save_state(state, path):
    """Persist everything the Space needs: demo-item features, model weights, tau, prototype, tags, users, titles."""
    ctx = state["ctx"]
    torch.save({"feats": state["feats"], "model": state["model"].state_dict(), "modalities": state["model"].modalities,
                "dim": state["model"].user_proj.out_features, "tau": state["tau"], "temp": state.get("temp", 0.01), "users": state["users"],
                "prototype": ctx["prototype"], "tags": ctx["tags"], "titles": state["titles"]}, path)


def load_state(path, encode_text):
    from microlens_robustness.models.recommender import Recommender
    d = torch.load(path)
    model = Recommender(d["modalities"], d["feats"]["text"].shape[1], d["dim"])
    model.load_state_dict(d["model"])
    ctx = dict(titles_by_row=d["titles"], tags=d["tags"], prototype=d["prototype"], encode_text=encode_text)
    return dict(feats=d["feats"], model=model.eval(), ctx=ctx, tau=d["tau"], temp=d.get("temp", 0.01), users=d["users"]), d["titles"]


def main(space_dir="."):
    """Entry point used by the Space's app.py: lazy CLIP text encoder on CPU, covers from covers/<row>.jpg."""
    import os
    from microlens_robustness.data.features import clip_encoders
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
        verdict = "CONFLICT: text down-weighted" if r["score"] < r["tau"] and corruption not in (
            "drop_text", "drop_visual") else "consistent"
        text = (f"alignment {r['score']:.3f} vs tau {r['tau']:.3f} -> {verdict}\n"
                f"audience overlap with clean top-10: corrupted {r['overlap_corrupted']:.1f}, "
                f"defended {r['overlap_defended']:.1f}\n"
                f"top-10 users clean {r['recs_clean']}\ncorrupted {r['recs_corrupted']}\ndefended {r['recs_defended']}")
        img = cover_path(int(item.split(":")[0])) if cover_path else None
        return img, text, weights(r["weights_before"]), weights(r["weights_after"])

    choices = [f"{r}: {t[:70]}" for r, t in titles.items()]
    with gr.Blocks(title="Cross-modal conflict inspector") as ui:
        gr.Markdown("Cold-start item: pick an item, corrupt its text, see the conflict score and the repair policy.")
        item = gr.Dropdown(choices, value=choices[0], label="Cold item")
        cor = gr.Dropdown(CORRUPTIONS, value="clickbait", label="Corruption")
        custom = gr.Textbox(label="Or type a custom title (encoded live with CLIP)")
        go = gr.Button("Analyze")
        img, info = gr.Image(label="Cover"), gr.Textbox(label="Conflict check", lines=6)
        before, after = gr.Label(label="Gate weights (naive)"), gr.Label(label="Gate weights (after policy)")
        go.click(run, [item, cor, custom], [img, info, before, after])
    return ui
