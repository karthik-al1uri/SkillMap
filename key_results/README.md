# Key results

The main figures and tables of the SkillMap project, collected in one place.

Data: 34,179 LinkedIn postings (2023-2024) with salary, after cleaning 123,849.

## Files

- `01_top_skills_plot.png`: the 15 most common skills and how many jobs list each.
- `02_skill_network_plot.png`: the 40 skill pairs with the highest lift, grouped by connected skills.
- `03_high_tier_share_by_rule_plot.png`: share of High-tier jobs for each rule in file 04; the dashed line is all jobs (33.3%).
- `04_association_rules_table.csv`: top 10 rules by lift and top 5 by High-tier share (support >= 0.05, confidence > 0.5, lift > 1.5).
- `05_confusion_matrix_plot.png`: held-out confusion matrix of the salary-tier classifier, as row percentages.
- `06_classification_metrics_table.csv`: held-out macro F1, ROC-AUC and accuracy with 95% intervals, per-tier F1, inner-CV F1 of the three candidates, test size.
- `07_job_clusters_pca_plot.png`: 8,000 sampled jobs on two PCA components, colored by K-Means cluster (k = 3).
- `08_clusters_and_outliers_table.csv`: jobs, mean salary and High-tier share per K-Means group; silhouette, Davies-Bouldin and noise for K-Means and DBSCAN; Isolation Forest outliers.
- `09_external_validation_plot.png`: accuracy on Adzuna postings and the number of top-20 rules reproduced on Adzuna and The Muse.
- `10_external_validation_table.csv`: Adzuna accuracy and macro F1 with intervals, always-High and always-Low baselines, rules reproduced at support 0.05 and 0.02.
- `11_targets_vs_results_table.csv`: each proposal target, the result, and whether it was met, missed or limited.

## Source

- Files 01-04: `notebooks/04_association_mining.ipynb`
- Files 05-06: `notebooks/05_classification.ipynb` (held-out values come from `scripts/evaluate_grouped_classification.py`)
- Files 07-08: `notebooks/06_clustering.ipynb`
- Files 09-10: `notebooks/08_muse_pipeline.ipynb` (with `notebooks/07_live_pipeline.ipynb` for Adzuna)
- File 11: summary of files 04, 06 and 08

Every number matches the final report. Tables round values to 4 decimals.
