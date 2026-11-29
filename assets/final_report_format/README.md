# Final report source

`main.tex` is the CSCI 5502 final report (ACM `acmart`, `sigconf,nonacm`). Its bibliography is
inline (`thebibliography`), so no BibTeX file is needed.

## Compile on Overleaf

1. Zip this folder (`main.tex`, `figures/`; the README, the two scripts and the JSON files are optional).
2. Overleaf → New Project → Upload Project → choose the zip.
3. Menu → Compiler: pdfLaTeX. `acmart` is part of TeX Live, so nothing else is needed.
4. Recompile twice so references and figure numbers settle, then check the log for undefined
   references and overfull boxes.

All paths in `main.tex` are relative (`figures/...`).

## Figures

| File | Source |
|---|---|
| `architecture.png` | Pipeline diagram, exported from `diagrams_v2/skillmap_high_level_v3.drawio` |
| `skill_network_top40.pdf` | `generate_figures.py` from `network_source.json` (40 highest-lift pairs among the 162 with support >= 0.05) |
| `cluster_pca_kmeans.pdf` | `generate_figures.py` from `pca_source.json` (PCA of the fixed 8,000-job sample, saved K-Means labels) |
| `grouped_confusion.pdf` | `generate_figures.py` from `grouped_confusion_source.json` (CV-selected model, 2026-11-24 run) |
| `feature_importance_top10.pdf` | `generate_figures.py` from `feature_importance_source.json` (earlier exploratory model, top 10) |
| `cluster_pca.png`, `skill_network.png`, `feature_importance.png` | Original pre-fix versions, kept but not used |

The replaced 2026-11-24 figures (`skill_network_verified.png`, `cluster_pca_verified.png`,
`feature_importance_historical.pdf`) are kept outside the repository in `../SkillMap-extras/old_figures/`.

Regenerate the four PDF figures with `python -B generate_figures.py`. It needs only matplotlib
and numpy, with no data, model or network. Each JSON input records the SHA-256 of the file it
was taken from. `network_source.json` and `pca_source.json` are rebuilt from the saved outputs with
`.venv/bin/python -B assets/final_report_format/extract_figure_sources.py` (run from the repository
root; it reads `data/processed/cleaned_jobs.csv` and `outputs/06_cluster_labels.csv` and writes nothing else).

## Numbers

Every number in `main.tex` comes from `outputs/mining_facts.md`, which
`scripts/build_final_facts.py` builds from `outputs/final_run_2026-11-24/` and the saved stage
outputs. Those directories are gitignored; a copy is kept outside the repository in
`../SkillMap-extras/final_run_2026-11-24/`.

## References

The seven proposal references and the seven library papers were checked against publisher or
indexing records on 2026-11-24. Corrections relative to the proposal slides:

- Han et al.: the 4th edition is by Han, Pei and Tong, published by Morgan Kaufmann in July 2022
  (Elsevier record, ISBN 978-0-12-811760-6). The proposal had "Han, Kamber and Pei", the 3rd
  edition's author list, and the year 2023.
- Samwi et al.: published in 2026 (vol. 8, no. 4, pp. 4074-4101), not 2024.
- Kablaoui and Salman: the DOI is 10.1109/ICECTA57148.2022.9990316 (the proposal had 57343).
- Khaouja et al.: the DOI is 10.1109/ACCESS.2021.3106120 (the proposal had 3107294).
- Debao et al.: three authors (Dai Debao, Ma Yinxia, Zhao Min).
- Senger et al.: cited as the NLP4HR 2024 version rather than the arXiv preprint.
