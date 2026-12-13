"""Draw the README figures.

python experiments/plot_figures.py   # needs results/betti.json for the second figure
"""

from __future__ import annotations

import json
from pathlib import Path

import discrete_morse as dm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from hassenet.data import geometric_complex  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOCAL = "#0072B2"
GREY = "#6B6B6B"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def _pad3(v):
    v = list(v)[:3]
    return tuple(v + [0] * (3 - len(v)))


def example_figure(seed: int = 901, n: int = 18):
    rng = np.random.default_rng(seed)
    K, P = geometric_complex(n, 1.2 / np.sqrt(n), 0.75, rng, return_points=True)
    V = dm.greedy_gradient_field(K)
    betti, m = _pad3(dm.betti_numbers(K, "Q")), _pad3(V.morse_vector)
    matched = {c for pair in V.pairs for c in pair}
    vert = {K.index[(v,)]: v for v in range(n)}

    def xy(cell):
        return P[list(K.simplices[cell])].mean(0)

    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    tris = K.cells(2)
    ax.add_collection(
        PolyCollection(
            [P[list(K.simplices[t])] for t in tris if t in matched], facecolor="#DADADA", edgecolor="none"
        )
    )
    crit_tris = [P[list(K.simplices[t])] for t in tris if t not in matched]
    if crit_tris:
        ax.add_collection(PolyCollection(crit_tris, facecolor=FOCAL, alpha=0.45, edgecolor="none"))
    edges = K.cells(1)
    ax.add_collection(
        LineCollection(
            [P[list(K.simplices[e])] for e in edges if e in matched], colors="#9A9A9A", linewidths=0.8
        )
    )
    ax.add_collection(
        LineCollection(
            [P[list(K.simplices[e])] for e in edges if e not in matched], colors=FOCAL, linewidths=2.4
        )
    )
    for f, c in V.pairs:
        a, b = xy(f), xy(c)
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#333333",
                "lw": 0.8,
                "mutation_scale": 7,
                "shrinkA": 1.5,
                "shrinkB": 0.5,
            },
        )
    crit_v = [vert[c] for c in K.cells(0) if c not in matched]
    other_v = [vert[c] for c in K.cells(0) if c in matched]
    ax.scatter(*P[other_v].T, s=10, color="#333333", zorder=3)
    ax.scatter(*P[crit_v].T, s=55, color=FOCAL, edgecolor="white", linewidth=0.8, zorder=4)
    ax.set_aspect("equal")
    ax.margins(0.04)
    ax.axis("off")
    ax.set_title(
        f"A greedy gradient field leaves {m[0]} + {m[1]} + {m[2]} critical cells;\n"
        f"the homology is b = ({betti[0]}, {betti[1]}, {betti[2]})",
        loc="left",
    )
    handles = [
        Line2D([], [], marker="o", ls="", color=FOCAL, markersize=7, label="critical vertex"),
        Line2D([], [], color=FOCAL, lw=2.4, label="critical edge"),
        Line2D(
            [], [], color="#333333", lw=0.8, marker=">", markersize=4, label="gradient pair (face → coface)"
        ),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.6)
    out = ROOT / "figures/morse_field_example.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print("wrote", out, "f =", K.f_vector, "b =", betti, "m =", m)
    return fig


SHORT = {
    "fvector-mlp": "f-vector MLP",
    "gin": "GIN on the 1-skeleton",
    "hasse-direct": "HasseNet",
    "hasse-rank": "+ rank head",
    "hasse-morse": "+ Morse field and head",
    "hasse-direct-local": "HasseNet, local readout",
    "hasse-rank-local": "+ rank head",
    "hasse-morse-local": "+ Morse field and head",
}


def results_figure():
    path = ROOT / "results/betti.json"
    if not path.exists():
        print("results/betti.json not found; run experiments/betti.py first")
        return None
    res = json.loads(path.read_text())
    splits = [
        ("test", "10–20 vertices (training sizes)"),
        ("larger", "30–45 vertices"),
        ("largest", "60–80 vertices"),
    ]
    keys = [k for k in SHORT if k in res["models"]]
    labels = [SHORT[k] for k in keys] + ["greedy Morse field alone"]
    y = np.arange(len(labels))[::-1].astype(float)
    # a small gap between the pooled models, the local-readout models and the baseline
    for i, k in enumerate(keys):
        if k.endswith("-local"):
            y[i] -= 0.4
    y[-1] -= 0.8
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True)
    for ax, (split, title) in zip(axes, splits, strict=True):
        for i, k in enumerate(keys):
            vals = np.array([100 * run[split]["exact"] for run in res["models"][k]["runs"]])
            color = FOCAL if k == "hasse-direct" else "#9A9A9A"
            ax.barh(y[i], vals.mean(), height=0.62, color=color, alpha=0.9 if k == "hasse-direct" else 0.55)
            ax.scatter(vals, np.full(len(vals), y[i]), s=9, color="#222222", zorder=3, linewidths=0)
            ax.text(vals.max() + 3, y[i], f"{vals.mean():.0f}", va="center", fontsize=7, color="#333333")
        g = 100 * res["greedy_morse"][split]
        ax.barh(y[-1], g, height=0.62, color="white", edgecolor="#6B6B6B", hatch="////", linewidth=0.6)
        ax.text(g + 2.5, y[-1], f"{g:.0f}", va="center", fontsize=7, color="#333333")
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 50, 100])
        ax.set_title(title, fontsize=8)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, labels)
    for t, k in zip(axes[0].get_yticklabels(), keys + ["greedy"], strict=True):
        if k == "hasse-direct":
            t.set_color(FOCAL)
    axes[1].set_xlabel("exact-match accuracy (%): b0, b1 and b2 all correct")
    n_test, n_seeds = res["config"]["test"], res["config"]["seeds"]
    fig.suptitle(
        "Message passing on the Hasse diagram generalizes best to larger complexes, but exact answers get rare",
        x=0.01,
        ha="left",
        fontsize=9,
    )
    fig.text(
        0.01,
        -0.02,
        f"Trained on 10–20 vertices only. {n_test} test complexes per size; bars: mean of {n_seeds} seeds (dots).",
        fontsize=7,
        color=GREY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=0.8)
    out = ROOT / "figures/size_generalization.png"
    fig.savefig(out)
    print("wrote", out)
    return fig


if __name__ == "__main__":
    example_figure()
    results_figure()
