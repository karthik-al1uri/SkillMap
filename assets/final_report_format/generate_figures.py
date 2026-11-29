"""Regenerate the report's confusion-matrix and feature-importance figures from small JSON inputs.

Run from this directory: python -B generate_figures.py
Needs only matplotlib and numpy; no data, model, training or network.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {"font.size": 8, "font.family": "serif", "pdf.fonttype": 42,
         "axes.edgecolor": "black", "axes.linewidth": 0.6}
NO_DATES = {"CreationDate": None, "ModDate": None}


def confusion(root):
    """Grayscale confusion matrix; shade is recall within each actual class."""
    data = json.loads((root / "figures/grouped_confusion_source.json").read_text())
    counts = np.asarray(data["confusion_matrix"], dtype=int)
    assert counts.shape == (3, 3) and int(counts.sum()) == data["assessment_jobs"]
    fractions = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.0, 2.5), layout="constrained")
    ax.imshow(fractions, cmap="Greys", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{counts[i, j]:,}\n{fractions[i, j]:.0%}", ha="center", va="center",
                    color="white" if fractions[i, j] > 0.55 else "black")
    ax.set_xticks(range(3), data["labels"])
    ax.set_yticks(range(3), data["labels"])
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted tier")
    ax.set_ylabel("Actual tier")
    fig.savefig(root / "figures/grouped_confusion.pdf", metadata=NO_DATES)
    plt.close(fig)


def importance(root):
    """One-gray horizontal bars for the top-10 features of the earlier exploratory model."""
    data = json.loads((root / "figures/feature_importance_source.json").read_text())
    rows = data["features"][:10][::-1]
    labels = [r["label"].split(": ", 1)[-1].lower() for r in rows]   # drop "skill:", "title word:", ...
    fig, ax = plt.subplots(figsize=(3.3, 2.4), layout="constrained")
    ax.barh(labels, [r["importance"] for r in rows], color="0.45", height=0.6)
    ax.set_xlabel("Share of total gain")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(root / "figures/feature_importance_top10.pdf", metadata=NO_DATES)
    plt.close(fig)


def network(root):
    """Strongest skill pairs by lift: white nodes sized by prevalence, gray edges widened by lift."""
    data = json.loads((root / "figures/network_source.json").read_text())
    nodes = {n["skill"]: n for n in data["nodes"]}
    lifts = np.array([e["lift"] for e in data["edges"]])
    fig, ax = plt.subplots(figsize=(3.3, 2.7), layout="constrained")
    for e in sorted(data["edges"], key=lambda e: e["lift"]):
        a, b = nodes[e["a"]], nodes[e["b"]]
        width = 0.5 + 2.5 * (e["lift"] - lifts.min()) / (lifts.max() - lifts.min())
        ax.plot([a["x"], b["x"]], [a["y"], b["y"]], color="0.7", linewidth=width, zorder=1,
                solid_capstyle="round")
    top = max(n["support"] for n in nodes.values())
    ax.scatter([n["x"] for n in nodes.values()], [n["y"] for n in nodes.values()],
               s=[12 + 160 * n["support"] / top for n in nodes.values()],
               facecolor="white", edgecolor="black", linewidth=0.7, zorder=2)
    for n in nodes.values():
        if n["label"]:
            dx, dy, ha, va = LABEL_OFFSETS.get(n["skill"], (0, 7, "center", "bottom"))
            ax.annotate(n["skill"], (n["x"], n["y"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=6.5, family="sans-serif", zorder=3)
    ax.margins(0.04)
    ax.axis("off")
    fig.savefig(root / "figures/skill_network_top40.pdf", metadata=NO_DATES)
    plt.close(fig)


def pca(root):
    """K-Means clusters on the first two principal components, separated by gray tone and marker."""
    data = json.loads((root / "figures/pca_source.json").read_text())
    points = np.asarray(data["points"])
    order = np.random.default_rng(42).permutation(len(points))   # no cluster is drawn wholly on top
    points = points[order]
    fig, ax = plt.subplots(figsize=(3.3, 2.6), layout="constrained")
    for cluster, (label, marker, gray) in PCA_STYLE.items():
        m = points[:, 2] == cluster
        ax.scatter(points[m, 0], points[m, 1], s=3, marker=marker, color=gray, linewidths=0,
                   label=label, rasterized=False)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, markerscale=3,
              handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    fig.savefig(root / "figures/cluster_pca_kmeans.pdf", metadata=NO_DATES)
    plt.close(fig)


# Label position per skill in points (dx, dy, ha, va); default is centered above the node.
LABEL_OFFSETS = {
    "design": (5, 3, "left", "bottom"),
    "planning": (-6, 3, "right", "bottom"),
    "management": (6, 2, "left", "bottom"),
    "development": (-6, 2, "right", "bottom"),
    "leadership": (6, 1, "left", "bottom"),
    "communication": (6, -2, "left", "top"),
    "compliance": (0, 6, "center", "bottom"),
    "safety": (0, -6, "center", "top"),
    "training": (0, 6, "center", "bottom"),
    "sales": (0, -6, "center", "top"),
}

# Saved K-Means cluster id -> (legend label, marker, gray level).
PCA_STYLE = {
    2: ("Technical", "^", "0.0"),
    0: ("Finance/admin", "s", "0.45"),
    1: ("Sales/service", "o", "0.75"),
}


def main():
    """Write all report figures next to their inputs."""
    root = Path(__file__).resolve().parent
    with plt.rc_context(STYLE):
        confusion(root)
        importance(root)
        network(root)
        pca(root)


if __name__ == "__main__":
    main()
