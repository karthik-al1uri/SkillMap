"""Write the small JSON inputs for the report's skill-network and PCA figures.

Run from the repository root: .venv/bin/python -B assets/final_report_format/extract_figure_sources.py
Reads data/processed/cleaned_jobs.csv and outputs/06_cluster_labels.csv (read-only), reuses the
canonical Stage 4 and Stage 6 code, and writes network_source.json and pca_source.json next to
the figures. generate_figures.py then draws the figures from these files alone.
"""
import hashlib
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
FIGURES = Path(__file__).resolve().parent / "figures"
sys.path.insert(0, str(ROOT))

from src import association, clustering  # noqa: E402
from src.preprocessing import load_cleaned_jobs  # noqa: E402

N_EDGES = 40        # strongest pairs by lift that the network figure draws
N_LABELS = 10       # most connected skills (ties broken by prevalence) that get a text label
PCA_SAMPLE = 8000   # same sample size and seed as outputs/06_clusters_pca.png
SEED = 42


def sha256(path):
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def network_source():
    """Top-N_EDGES co-occurrence pairs by lift, with a Kamada-Kawai layout (edge length 1 / lift)."""
    jobs = load_cleaned_jobs(ROOT / "data/processed/cleaned_jobs.csv")
    onehot = association.encode_transactions(jobs["matched_skills"].tolist())
    itemsets = association.mine_frequent_itemsets(onehot)
    graph = association.build_cooccurrence_graph(itemsets, len(jobs))
    ranked = sorted(graph.edges(data=True), key=lambda e: (-e[2]["lift"], e[0], e[1]))
    kept = ranked[:N_EDGES]
    shown = nx.Graph()
    for u, v, d in kept:
        shown.add_edge(u, v, lift=d["lift"], distance=1.0 / d["lift"])
    pos = nx.kamada_kawai_layout(shown, weight="distance")
    xy = np.array([pos[n] for n in shown.nodes])
    xy -= xy.mean(axis=0)
    _, _, axes = np.linalg.svd(xy, full_matrices=False)   # rotate the long axis to horizontal
    xy = xy @ axes.T
    pos = dict(zip(shown.nodes, xy))
    degree = dict(shown.degree())
    order = sorted(shown.nodes, key=lambda n: (-degree[n], -graph.nodes[n]["support"], n))
    return {
        "description": f"Top {N_EDGES} of {graph.number_of_edges()} skill pairs with support >= 0.05, ranked by lift",
        "all_pairs": graph.number_of_edges(),
        "min_lift_shown": min(d["lift"] for _, _, d in kept),
        "nodes": [{"skill": n, "support": graph.nodes[n]["support"], "degree": degree[n],
                   "x": float(pos[n][0]), "y": float(pos[n][1]), "label": n in order[:N_LABELS]}
                  for n in sorted(shown.nodes)],
        "edges": [{"a": u, "b": v, "lift": d["lift"]} for u, v, d in kept],
        "source_files": {"data/processed/cleaned_jobs.csv": sha256(ROOT / "data/processed/cleaned_jobs.csv")},
    }


def pca_source():
    """PCA(2) coordinates of the fixed 8,000-job sample, with saved K-Means labels."""
    jobs, matrix = clustering.load_skill_matrix(ROOT)
    has_skills = (matrix.sum(axis=1) > 0).to_numpy()
    X = matrix.to_numpy(dtype=float)[has_skills]
    labels_path = ROOT / "outputs/06_cluster_labels.csv"
    saved = pd.read_csv(labels_path, dtype={"job_id": str}).set_index("job_id")
    ids = jobs["job_id"].astype(str).to_numpy()[has_skills]
    km = saved.loc[ids, "kmeans_cluster"].to_numpy()
    names = saved.drop_duplicates("kmeans_cluster").set_index("kmeans_cluster")["kmeans_cluster_name"].to_dict()
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(PCA_SAMPLE, len(X)), replace=False)
    coords = pca.transform(X[idx]) + rng.normal(scale=0.03, size=(len(idx), 2))  # same jitter as Stage 6
    return {
        "description": "PCA(2) of multi-hot skills, fixed 8,000-job sample (seed 42), saved K-Means labels",
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "cluster_counts": {names[c]: int((km == c).sum()) for c in sorted(names) if c >= 0},
        "names": {str(c): names[c] for c in sorted(names) if c >= 0},
        "points": [[round(float(x), 4), round(float(y), 4), int(c)] for (x, y), c in zip(coords, km[idx])],
        "source_files": {"data/processed/cleaned_jobs.csv": sha256(ROOT / "data/processed/cleaned_jobs.csv"),
                         "outputs/06_cluster_labels.csv": sha256(labels_path)},
    }


def main():
    """Write both JSON sources."""
    for name, build in (("network_source.json", network_source), ("pca_source.json", pca_source)):
        (FIGURES / name).write_text(json.dumps(build(), indent=1) + "\n")
        print("wrote", FIGURES / name)


if __name__ == "__main__":
    main()
