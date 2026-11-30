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

The data figures are exported by the figure cell at the end of notebooks 04, 05, 06 and 08. Each
cell writes a vector PDF (used by `main.tex`) and a 300 dpi PNG to the folder in
`SKILLMAP_FIGURES_DIR`, which defaults to `assets/final_report_format/figures/`. The plotting code
lives only in those cells. The palette is muted blue, orange, green, purple and gray, the figures
have no titles, every plot has a closed black frame (0.8 pt), and text is at least 7 pt at final
size. Figures are saved with `bbox_inches="tight"` and 0.1 in padding, so no text touches the image
edge. `main.tex` draws a thin black frame around every figure with the `\framedfig{width}{file}`
macro (0.5 pt rule, no padding), which shrinks the image by the frame width so it still fits.

| File | Notebook | Source |
|---|---|---|
| `architecture.png` | — | Pipeline diagram, exported from `diagrams_v2/skillmap_high_level_v3.drawio` |
| `top_rules.pdf` / `.png` | 04 | Lift of the 8 highest-lift rules from `top_rules` (Step 4) |
| `skill_network.pdf` / `.png` | 04 | 40 highest-lift pairs among the 162 with support >= 0.05 (31 skills, all labeled); colors are greedy-modularity groups on those 40 pairs |
| `f1_vs_target.pdf` / `.png` | 05 | Held-out macro F1 with 95% interval and mean inner-CV macro F1 of the three families, from `outputs/final_run_2026-11-24/classifier/report.json`; dashed line at 0.75 |
| `grouped_confusion.pdf` / `.png` | 05 | Grouped-CV classifier on 6,836 held-out jobs, from the same `report.json` |
| `feature_importance.pdf` / `.png` | 05 | Top 6 features of the earlier exploratory model (XGBoost + title & company TF-IDF); color and legend give the feature type |
| `cluster_pca.pdf` / `.png` | 06 | PCA of the fixed 8,000-job sample (seed 42) with the K-Means labels; outlines are half-mass density contours; every sampled job is drawn, axes span the full range plus a 4% margin |
| `external_validation.pdf` / `.png` | 08 | Left: Adzuna accuracy of the historical model vs always-High, from `outputs/final_run_2026-11-24/live_2026-10-14/report.json`. Right: rules reproduced out of 20, Adzuna from `outputs/07_rules_comparison.csv`, The Muse from the notebook's `validation` |

The figures in the repository come from running notebooks 04, 05, 06 and 08 on 2026-11-29 in an
isolated copy of the project (`../SkillMap-extras/figure_run_2026-11-29/round3/`, with a
loopback-only network guard), so the canonical `outputs/` and `data/` folders were not written.
Earlier figure versions are kept outside the repository in `../SkillMap-extras/old_figures/`.

The JSON files in `figures/` (`network_source.json`, `pca_source.json`,
`grouped_confusion_source.json`, `feature_importance_source.json`) hold the data behind the
figures, with the SHA-256 of each file they were taken from. `generate_figures.py` and
`extract_figure_sources.py` are the older scripts that drew the earlier grayscale versions from
those files under the old file names; `main.tex` no longer uses their output.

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
