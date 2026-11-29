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
    """Black horizontal bars for the top-20 features of the historical saved model."""
    data = json.loads((root / "figures/feature_importance_source.json").read_text())
    rows = data["features"][::-1]
    fig, ax = plt.subplots(figsize=(3.3, 3.6), layout="constrained")
    ax.barh([r["label"] for r in rows], [r["importance"] for r in rows], color="black", height=0.6)
    ax.set_xlabel("Share of total gain")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(root / "figures/feature_importance_historical.pdf", metadata=NO_DATES)
    plt.close(fig)


def main():
    """Write both figures next to their inputs."""
    root = Path(__file__).resolve().parent
    with plt.rc_context(STYLE):
        confusion(root)
        importance(root)


if __name__ == "__main__":
    main()
