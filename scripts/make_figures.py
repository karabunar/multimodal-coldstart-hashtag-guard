"""Figures drawn from the result tables archived in docs/results/.

Run from the repository root: python scripts/make_figures.py (Turkish labels, docs/figures/)
or python scripts/make_figures.py en (English labels, docs/figures/en/, for the manuscript)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS, OUT = Path("docs/results"), Path("docs/figures")
INK, MUTED, GRID, REF = "#191919", "#666666", "#e4e4e4", "#8a8a8a"
V1, V2 = "#257de0", "#f47230"
CONDS = ["clean", "spam_popular", "spam_rare", "clickbait", "random_swap"]
NAMES = ["temiz", "spam_popular", "spam_rare", "clickbait", "random_swap"]
C1_LIMIT = -2.0
# clean NDCG@20 change on each version's own tuning pool (cold-val): v1 split 0, v2 mean of splits 0, 5, 6
TUNING = {"v1": 1.0, "v2": 0.8}
LANG = "tr"
ENGLISH = {
    "temiz": "clean",
    "NDCG@20 değişimi, no_guard'a göre (%)": "NDCG@20 change vs. no_guard (%)",
    "NDCG@20 değişimi (%)": "NDCG@20 change (%)",
    "ayar havuzu\n(cold-val)": "tuning pool\n(cold-val)",
    "C1 sınırı (−%2)": "C1 limit (−2%)",
    "temiz veride NDCG@20 değişimi (%)": "NDCG@20 change on clean data (%)",
    "saldırılan öğelerin top-20 payı (%)": "top-20 share of attacked items (%)",
    "aynı öğeler, temiz": "same items, clean",
}


def tr(text):
    return ENGLISH.get(text, text) if LANG == "en" else text

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.titlesize": 9,
                     "legend.frameon": False, "savefig.dpi": 220})


def style(ax, axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name, handles):
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / name)
    plt.close(fig)


def key(label, marker, color, filled=True):
    return plt.Line2D([], [], linestyle="none", marker=marker, markersize=7, color=color,
                      markerfacecolor=color if filled else "white", label=label)


def dot(ax, y, x, lo, hi, marker, color, filled=True):
    ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
    ax.plot(x, y, marker=marker, markersize=7, color=color, markeredgewidth=1.5,
            markerfacecolor=color if filled else "white", zorder=3)


def condition_axis(ax):
    ax.set_yticks(range(len(NAMES)), [tr(n) for n in NAMES])
    ax.set_ylim(len(NAMES) - 0.5, -0.5)
    ax.axvline(0, color=INK, linewidth=1)
    ax.plot([C1_LIMIT, C1_LIMIT], [-0.4, 0.4], color=INK, linewidth=1, linestyle=":")
    ax.set_xlabel(tr("NDCG@20 değişimi, no_guard'a göre (%)"))
    style(ax)


def pick(table, **where):
    for column, value in where.items():
        table = table[table[column] == value]
    if len(table) != 1:
        raise ValueError(f"expected one row for {where}, found {len(table)}")
    return table.iloc[0]


def first_confirmation():
    m = pd.read_csv(RESULTS / "guard_v1_metrics.csv")
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    for split, offset, filled in ((1, -0.16, True), (2, 0.16, False)):
        for i, cond in enumerate(CONDS):
            where = dict(split=split, rec="R1", cond=cond, rho=0.0 if cond == "clean" else 0.5)
            guard, base = pick(m, variant="guard", **where), pick(m, variant="no_guard", **where).ndcg
            dot(ax, i + offset, *(100 * v / base for v in (guard.ndcg_diff, guard.ndcg_diff_lo, guard.ndcg_diff_hi)),
                "o", V1, filled)
    condition_axis(ax)
    save(fig, "v1_confirmation.png", [key("v1, split 1", "o", V1), key("v1, split 2", "o", V1, False)])


def comparison(split):
    return pd.read_csv(RESULTS / f"guard_v2_comparison_split{split}.csv")


def second_confirmation():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharex=True, sharey=True)
    for ax, split in zip(axes, (3, 4)):
        t = comparison(split)
        for variant, offset, marker, color in (("guard_v1", -0.16, "o", V1), ("guard", 0.16, "s", V2)):
            for i, cond in enumerate(CONDS):
                where = dict(rec="R1", cond=cond, rho=0.0 if cond == "clean" else 0.5)
                row, base = pick(t, variant=variant, **where), pick(t, variant="no_guard", **where).ndcg
                dot(ax, i + offset, *(100 * row[f"vs_no_guard_ndcg{s}"] / base for s in ("", "_lo", "_hi")),
                    marker, color)
        condition_axis(ax)
        ax.set_title(f"split {split}")
        ax.set_xlabel(tr("NDCG@20 değişimi (%)"))
    save(fig, "v1_v2_confirmation.png", [key("v1", "o", V1), key("v2", "s", V2)])


def clean_transfer():
    transfer = pd.read_csv(RESULTS / "guard_v2_transfer.csv")
    m = pd.read_csv(RESULTS / "guard_v1_metrics.csv")

    def from_transfer(variant, split):
        rows = transfer[(transfer.split == split) & (transfer.rec == "R1") & (transfer.cond == "clean")
                        & (transfer.variant == variant)].drop_duplicates("ndcg")
        row = pick(rows)
        return 100 * row["diff"] / row.no_guard_ndcg

    def from_confirmation(variant, split):
        where = dict(rec="R1", cond="clean")
        t = comparison(split)
        return 100 * pick(t, variant=variant, **where).vs_no_guard_ndcg / pick(t, variant="no_guard", **where).ndcg

    def from_first(split):
        where = dict(split=split, rec="R1", cond="clean")
        return 100 * pick(m, variant="guard", **where).ndcg_diff / pick(m, variant="no_guard", **where).ndcg

    stages = ["ayar havuzu\n(cold-val)", "split 1, 2\ncold-test", "split 5, 6\ncold-test", "split 3, 4\ncold-test"]
    values = {"v1": [[TUNING["v1"]], [from_first(s) for s in (1, 2)], [from_transfer("v1", s) for s in (5, 6)],
                     [from_confirmation("guard_v1", s) for s in (3, 4)]],
              "v2": [[TUNING["v2"]], [], [from_transfer("v2", s) for s in (5, 6)],
                     [from_confirmation("guard", s) for s in (3, 4)]]}
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    for version, side, marker, color in (("v1", -1, "o", V1), ("v2", 1, "s", V2)):
        for x, points in enumerate(values[version]):
            for j, value in enumerate(sorted(points)):
                px = x + side * ((0.13 if len(points) == 1 else 0.08) + 0.14 * j)
                ax.plot(px, value, marker=marker, markersize=7, color=color, linestyle="none", zorder=3)
                above = j == len(points) - 1  # the lower value of a pair is labelled below, the higher above
                ax.annotate(f"{value:+.1f}".replace("-", "−"), (px, value), xytext=(0, 8 if above else -8),
                            textcoords="offset points", ha="center", va="bottom" if above else "top",
                            fontsize=7.5, color=MUTED)
    ax.axhline(0, color=INK, linewidth=1)
    ax.axhline(C1_LIMIT, color=INK, linewidth=1, linestyle=":")
    ax.annotate(tr("C1 sınırı (−%2)"), (1.0, C1_LIMIT), xytext=(0, -10), textcoords="offset points", ha="center",
                fontsize=7.5, color=MUTED)
    ax.set_xticks(range(len(stages)), [tr(x) for x in stages])
    ax.set_xlim(-0.6, len(stages) - 0.4)
    ax.set_ylim(-21, 4)
    ax.set_ylabel(tr("temiz veride NDCG@20 değişimi (%)"))
    style(ax, "y")
    ax.spines["bottom"].set_visible(False)
    save(fig, "clean_transfer.png", [key("v1", "o", V1), key("v2", "s", V2)])


def exposure():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), sharex=True, sharey=True)
    for ax, split in zip(axes, (3, 4)):
        t = comparison(split)
        for variant, offset, marker, color in (("no_guard", -0.22, "D", REF), ("guard_v1", 0.0, "o", V1),
                                               ("guard", 0.22, "s", V2)):
            for i, cond in enumerate(CONDS[1:]):
                row = pick(t, rec="R1", variant=variant, cond=cond, rho=0.1)
                ax.plot(100 * row.share, i + offset, marker=marker, markersize=7, color=color, linestyle="none",
                        zorder=3)
                clean = 100 * row.share_clean
        ax.axvline(clean, color=INK, linewidth=1, linestyle=":")
        ax.set_yticks(range(4), NAMES[1:])
        ax.set_ylim(3.5, -0.5)
        ax.set_xlim(0, 37)
        ax.set_title(f"split {split}")
        ax.set_xlabel(tr("saldırılan öğelerin top-20 payı (%)"))
        style(ax)
    save(fig, "exposure.png", [key("no_guard", "D", REF), key("v1", "o", V1), key("v2", "s", V2),
                               plt.Line2D([], [], color=INK, linestyle=":", label=tr("aynı öğeler, temiz"))])


if __name__ == "__main__":
    if sys.argv[1:] == ["en"]:
        LANG, OUT = "en", OUT / "en"
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (first_confirmation, second_confirmation, clean_transfer, exposure):
        draw()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
