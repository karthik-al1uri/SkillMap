# CLAUDE.md — SkillMap Project

## Current implementation contract

Never add Co-Authored-By trailers. Do not commit progress_report.md or new data/output artifacts. progress_report.md is untracked and gitignored (2026-11-24). Re-run evidence is in outputs/final_run_2026-11-24/ (gitignored), with a durable copy in ../SkillMap-extras/final_run_2026-11-24/. Never keep evidence in /private/tmp: macOS clears it.

The stage narratives below carry post-fix values (updated 2026-11-24). outputs/mining_facts.md (built by `scripts/build_final_facts.py`; commands in README "Reproduce the final results") is the single source for report numbers; do not copy numbers from older reports or notebooks. The November 1 saved classifier scores are exploratory because model-family selection used the test split. All new selection must use training CV with fold-contained preprocessing; label any reused-data evaluation honestly.

During bounded implementation, canonical data/, outputs/, databases, snapshots and model artifacts are read-only. Use explicit fresh isolated output paths. No network requests, API fetches, installations, heavy training or Git-history changes without separate approval. Do not run the warehouse rebuild or the historical pipeline commands below against canonical artifacts.

## Overview
You are helping build **SkillMap** — a data mining pipeline that analyzes large-scale job posting data to answer three core questions:
1. Which skills consistently appear together and predict higher compensation?
2. Do distinct job role archetypes exist beyond traditional job titles?
3. Can salary tier be reliably predicted from job posting features alone?

---

## Project Structure
```
SkillMap/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example          ← template; real credentials go in .env (gitignored, never commit)
├── data/
│   ├── raw/              ← one folder per dataset (see Datasets); gitignored
│   │   ├── linkedin_jobs/
│   │   ├── linkedin_postings/
│   │   ├── ds_salaries/
│   │   ├── adzuna_live/  ← Stage 7 API cache: pages/, raw_jobs.json, live_jobs.csv, api_calls.json
│   │   └── muse_live/    ← Stage 8 API cache: pages/, raw_jobs.json, live_jobs.csv, fetch_log.json
│   └── processed/        ← pipeline outputs go here; gitignored
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_data_warehouse.ipynb
│   ├── 04_association_mining.ipynb
│   ├── 05_classification.ipynb
│   ├── 06_clustering.ipynb
│   ├── 07_live_pipeline.ipynb
│   └── 08_muse_pipeline.ipynb
├── src/
│   ├── preprocessing.py
│   ├── warehouse.py
│   ├── association.py
│   ├── classification.py
│   ├── clustering.py
│   ├── live_pipeline.py
│   └── muse_pipeline.py
└── outputs/
```

---

## Datasets
Each dataset lives in its own folder under `data/raw/`. Do not modify raw files. Raw data is gitignored (files are up to 4.8 GB); see README for download links. The multi-file datasets are **not merged yet** — joins happen in Stage 2.

### `data/raw/linkedin_jobs/` — 1.3M LinkedIn Jobs & Skills 2024
Join key across all files: `job_link`. No salary columns.

| File | Size | Columns |
|---|---|---|
| linkedin_job_postings.csv | 396 MB | job_link, last_processed_time, got_summary, got_ner, is_being_worked, job_title, company, job_location, first_seen, search_city, search_country, search_position, job_level, job_type |
| job_skills.csv | 642 MB | job_link, job_skills (comma-separated skill string) |
| job_summary.csv | 4.8 GB | job_link, job_summary (full description text) |

### `data/raw/linkedin_postings/` — LinkedIn Job Postings 2023-2024
Join key: `job_id` (jobs/*), `company_id` (companies/*); `skill_abr` / `industry_id` map via `mappings/`.

| File | Columns |
|---|---|
| postings.csv (493 MB) | job_id, company_name, title, description, max_salary, pay_period, location, company_id, views, med_salary, min_salary, formatted_work_type, applies, original_listed_time, remote_allowed, job_posting_url, application_url, application_type, expiry, closed_time, formatted_experience_level, skills_desc, listed_time, posting_domain, sponsored, work_type, currency, compensation_type, normalized_salary, zip_code, fips |
| jobs/salaries.csv | salary_id, job_id, max_salary, med_salary, min_salary, pay_period, currency, compensation_type |
| jobs/job_skills.csv | job_id, skill_abr |
| jobs/job_industries.csv | job_id, industry_id |
| jobs/benefits.csv | job_id, inferred, type |
| companies/companies.csv | company_id, name, description, company_size, state, country, city, zip_code, address, url |
| companies/company_industries.csv | company_id, industry |
| companies/company_specialities.csv | company_id, speciality |
| companies/employee_counts.csv | company_id, employee_count, follower_count, time_recorded |
| mappings/skills.csv | skill_abr, skill_name |
| mappings/industries.csv | industry_id, industry_name |

Note: salary columns are `min_salary`/`max_salary`/`med_salary` (plus `normalized_salary`, annualized); `pay_period` mixes hourly/monthly/yearly. Experience level is `formatted_experience_level`.

### `data/raw/ds_salaries/` — Data Science Salaries 2020-2025
| File | Columns |
|---|---|
| DataScience_salaries_2025.csv (93,597 rows) | work_year, experience_level, employment_type, job_title, salary, salary_currency, salary_in_usd, employee_residence, remote_ratio, company_location, company_size |
| DataScience_salaries_2025.json | same data in JSON |

Note: there is no `work_type` column — use `remote_ratio` (0/50/100) and `employment_type`.

---

## Tech Stack
- **pandas, NumPy** — data processing
- **spaCy, NLTK** — NLP and skill extraction
- **mlxtend** — Apriori and FP-Growth association mining
- **scikit-learn** — classification and clustering
- **XGBoost** — gradient boosted salary classifier
- **NetworkX** — skill co-occurrence graph
- **Matplotlib, Plotly** — visualization

Install all with:
```bash
pip install -r requirements.txt
```

Local environment: Homebrew Python blocks `pip install` (PEP 668), so the project uses `.venv/` (gitignored), created with `--system-site-packages`. It reuses the system pandas/numpy/matplotlib/networkx/sklearn and adds mlxtend, ipython, xgboost, and mord (python-dotenv, requests, and beautifulsoup4 come from the system site-packages). xgboost needs `brew install libomp`. Run pipelines with `.venv/bin/python -m src.<module>`.

---

## Pipeline Instructions

### Stage 1 — Data Ingestion (`notebooks/01_data_ingestion.ipynb`)
- Load all three CSV files from `data/raw/`
- Print shape, column names, and sample rows for each
- Check for nulls and data types
- Save a merged exploration summary to `outputs/01_summary.txt`

### Stage 2 — Data Preprocessing (`notebooks/02_preprocessing.ipynb`, `src/preprocessing.py`)
**Status: complete.** Run with `python -m src.preprocessing` (~8 min).
- Main table: `linkedin_postings/postings.csv`, joined with `jobs/salaries.csv`, `jobs/job_skills.csv` + `mappings/skills.csv`, and `jobs/job_industries.csv` + `mappings/industries.csv`
- Normalize job titles to lowercase and strip whitespace
- Salary: `normalized_salary` is primary (pay_period annualized: hourly x2080, weekly x52, biweekly x26, monthly x12). Drop rows with no salary, non-USD rows, and salaries outside $10k-$1M. Impute remaining gaps by `experience_level` median
- Drop reposted duplicate ads (same company_name, title, description, normalized_salary; 1,425 rows). Without this, copies land on both sides of Stage 5's split and inflate scores
- Discretize salary into three tiers at the 33rd/66th percentiles: Low (<= $62,400), Mid (<= $109,200), High
- `skills_list` = 35 coarse job-function categories. `matched_skills` = concrete skills: 245 skills = the top 200 (`TOP_N_SKILLS`) from `linkedin_jobs/job_skills.csv` (spelling variants and `SKILL_SYNONYMS` merged, `EXCLUDED_TERMS` benefits/boilerplate removed) + 50 technical `FORCED_SKILLS` (45 beyond the top 200), regex-matched in each posting's description. Phrases containing another skill ("project management" ⊃ "management") are matched first and blanked out of the text, so there are no tautological rules. Ambiguous technical terms (r, go, rust, swift, spark, airflow, dbt, transformers) use context regexes in `SKILL_PATTERNS`. Mean 11.1 skills per job; 99.2% of jobs have ≥ 1 (268 have none); 14.8% (5,057) have ≥ 1 forced technical skill. **Stages 4-6 should use `matched_skills`**
- Outputs:
  - `data/processed/cleaned_jobs.csv` (34,179 rows): job_id, job_title, company_name, location, experience_level, industry, skills_list, matched_skills, normalized_salary, salary_tier. Read it with `src.preprocessing.load_cleaned_jobs()` so the list columns are parsed
  - `data/processed/linkedin_jobs_skills.csv` (1.29M job_link → skills_list)
  - `data/processed/skill_vocabulary.csv`
  - `outputs/02_summary.txt`

### Stage 3 — Data Warehousing (`notebooks/03_data_warehouse.ipynb`, `src/warehouse.py`)
**Status: complete.** Run with `python -m src.warehouse` (~5 s). Output: `data/processed/skillmap.db` (SQLite, ~63 MB) and `outputs/03_summary.txt`.
- Fact table `job_postings` at (job, skill) grain: job_id, skill_id, location_id, company_id, time_id, salary_tier, experience_level, normalized_salary (436,441 rows). Jobs with no skills get one row with skill_id NULL
- Dimensions:
  - `dim_skills`: skill_type 'extracted' = 245 matched_skills, 'category' = 35 LinkedIn categories
  - `dim_location`: city/state/location_type parsed from the raw string
  - `dim_company`: company_size 0-7, latest employee_count; company_id 0 = Unknown
  - `dim_time`: time_id YYYYMMDD, from original_listed_time
  - `dim_industry` + `bridge_job_industry` (jobs have up to 3 industries)
- **`v_jobs` view = one row per job. Use it for any salary aggregate**, since the fact table repeats salary per skill
- OLAP queries (in `src/warehouse.OLAP_QUERIES`): top 10 skills, average salary by experience level, job count by industry × state

### Stage 4 — Association Rule Mining (`notebooks/04_association_mining.ipynb`, `src/association.py`)
- Load skill lists per job posting as transactions
- Apply Apriori algorithm (min_support=0.05) using mlxtend
- Generate association rules filtered by:
  - confidence > 0.5
  - lift > 1.5
- Build a skill co-occurrence graph using NetworkX
- Output top 20 rules sorted by lift to `outputs/04_association_rules.csv`
- Plot top skill co-occurrence network and save to `outputs/04_skill_network.png`

**Status: complete.** Run with `python -m src.association` (~2 s). Transactions = `matched_skills`.
- All jobs: 284 frequent itemsets, 62 rules pass the filters, graph has 39 skills / 162 edges. The plot draws edges with lift >= 1.2 (`PLOT_MIN_LIFT`)
- High-tier jobs only: 162 rules → `outputs/04_high_salary_rules.csv`. Each rule has `jobs_with_itemset`, `high_tier_rate`, and `high_tier_lift` (High share among ALL jobs with the itemset ÷ 33.3% baseline), which shows whether a combination actually predicts High pay
- Low-support pass (`LOW_SUPPORT` = 0.02, all jobs, same filters; technical = `FORCED_SKILLS`) → `outputs/04_technical_rules_low_support.csv`. Only agile/sql/python/aws/azure reach 2%. 10 technical rules, all new (support < 0.05), each pairing python/sql/agile with engineering/design/development, 66-81% High. Three are not already in the High-tier rules: python+development, sql+design, sql+development. Tech-tech pairs stay < 2% (python+sql 1.5%) but are the best paid (aws+python 88% High); `technical_pairs()` lists them
- Summary: `outputs/04_summary.txt`

### Stage 5 — Classification (`notebooks/05_classification.ipynb`, `src/classification.py`)
- Features: extracted skills (TF-IDF), experience_level, company_size, location, industry
- Target: salary_tier (Low / Mid / High)
- Train three models:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. XGBoost
- Use 80/20 train-test split with stratification
- Evaluate all three using:
  - F1-score (macro) — target > 0.75
  - ROC-AUC — target > 0.80
  - Confusion matrix
- Save best model to `outputs/05_best_model.pkl`
- Save results comparison to `outputs/05_classification_results.csv`

**Status: complete.** Run with `python -m src.classification` (~2.5 min, mostly the Model 4 grid search). Features as specified by the user (multi-hot skills rather than TF-IDF):
- `matched_skills` multi-hot (245 columns)
- experience_level ordinal: Internship 0, Entry 1, Associate 2, Mid-Senior 3, Director 4, Executive 5, Unknown −1
- company_size ordinal 0-8 binned from warehouse `employee_count`
- top 20 states one-hot + Other
- top 15 industries multi-hot + Other
- n_matched_skills (count). A `salary_per_skill` feature was rejected: it is computed from the target (leakage)

Top states and industries are chosen on the train split only.
- Model 4 `XGBoost + title & company TF-IDF` = base features + TF-IDF of the top 50 job-title words and top 30 company-name words (stop words and legal suffixes removed, fit on train). Hyperparameters come from a 3-fold CV grid search on train only (max_depth 4/6/8 × n_estimators 200/400 × lr 0.05/0.1 × subsample 0.8/1.0, ~2.5 min); best was 400 trees, depth 8, lr 0.1, subsample 0.8
- Results (test; **historical exploratory**: the test split influenced model-family selection):
  - XGBoost + title & company TF-IDF: F1 0.7283 / AUC 0.8923 (re-run 2026-11-24 with current code; training CV also picks it, CV F1 0.725. The Nov 1 saved model scored 0.7273 / 0.8921; the gap comes from the Nov 15 refactor: single-thread fits, rebuilt text pipeline)
  - Random Forest: 0.7047 / 0.8724
  - XGBoost: 0.6793 / 0.8579
  - LR: 0.6282 / 0.8147
- **Training-CV-only result (report's primary Q3 result):** `scripts/evaluate_grouped_classification.py`, description-grouped outer fold 0 (27,343 train / 6,836 test), inner 3-fold CV picks fixed XGBoost (CV F1 0.6837 vs logistic 0.6692, ordinal 0.6429). Test: macro F1 0.6959 [0.6851, 0.7072], AUC 0.8699, accuracy 0.7008, F1 Low/Mid/High 0.779/0.570/0.738. Re-run 2026-11-24 reproduced the Nov 11 values exactly
- **F1 > 0.75 target not met by any model; AUC target met by all.** The 245-skill vocabulary added ~0.01-0.02 F1 to every model; company TF-IDF added nothing (title-only with 600 trees scored 0.731). Exploration: 2,000 title 1-2 grams reached ~0.74, still short. Errors are almost all at the Mid-tier boundary
- Ordinal experiment (Models 5-6, `mord`, same base + TF-IDF features as Model 4, standardized): Ordinal Ridge F1 0.606 / AUC 0.817, Logistic IT 0.641 / 0.820. A multinomial LR control on the same features scores 0.668. **Ordinal doesn't help:** Ordinal Ridge's higher Mid F1 (0.558 vs control 0.536) comes from predicting Mid for 57% of jobs. The results CSV has per-tier F1 (`f1_low`/`f1_mid`/`f1_high`)
- Outputs: `05_classification_results.csv`, `05_best_model.pkl` (dict with model + feature metadata), `05_confusion_matrix.png`, `05_feature_importance.png`, `05_summary.txt`

### Stage 6 — Clustering (`notebooks/06_clustering.ipynb`, `src/clustering.py`)
- Vectorize job postings using TF-IDF on skill columns
- Apply K-Means (k=5 to 10, use elbow method to pick k)
- Apply DBSCAN (tune eps and min_samples)
- Evaluate both using:
  - Silhouette Score — target > 0.50
  - Davies-Bouldin Index — target < 1.0
- Label each cluster with top 5 skills
- Save cluster assignments to `outputs/06_cluster_labels.csv`
- Plot cluster visualization (PCA to 2D) and save to `outputs/06_clusters.png`

**Status: complete.** Run with `python -m src.clustering` (~1 min). As requested by the user, the actual setup uses multi-hot `matched_skills` (not TF-IDF), K-Means k = 3-10 chosen by silhouette, and DBSCAN min_samples = 20.
- **DBSCAN eps:** candidates are the √n steps of the k-distance staircase (10th-90th percentile). The pick is the best silhouette with ≥ 2 clusters and ≤ 50% noise
- **Jobs with no matched skills:** 268, labelled −1
- **Results:** targets **not met**
  - K-Means k = 3: silhouette 0.056, DB 4.75. No elbow; silhouette < 0.06 for every k
  - DBSCAN eps = 2.83: 2 clusters (99.9% in one), 29.1% noise, silhouette 0.192, DB 0.92 (DB target met)
  - TF-IDF → SVD(10) sensitivity check: silhouette 0.14
  - Conclusion: skill profiles form a continuum
- **Clusters (named via `SKILL_THEMES`; lift > 1 defines skills):**
  - Data, Tech & Engineering (18%, mean $132k, 64% High)
  - Finance, Compliance & Administration (31%, mean $100k)
  - Sales, Retail & Customer Service (50%, mean $82k)
- **Outlier detection:** Isolation Forest (contamination 0.01, 300 trees) on multi-hot skills + experience ordinal + salary flags 342 jobs → `06_outliers.csv`. The anomaly score is driven by skill count (Spearman 0.95; flagged jobs average 30.1 skills vs 11.1), **not** salary mismatch: 5.8% of flagged jobs have |z| > 2 log-salary within their (cluster, experience) group, vs 4.6% overall. Sensitivity run (skills → SVD(10)): 42% overlap, 7.9% mismatches
- **t-SNE** (perplexity 30, `max_iter` 1000, same 8,000-job sample as PCA) → `06_clusters_tsne.png` (2×2: PCA/t-SNE × K-Means cluster/salary tier). kNN overlap with 245-D: t-SNE 18.4% vs PCA 3.4%. Still one mass, no islands. High-tier hotspots (≥ 70% of 30 neighbours High, DBSCAN on t-SNE): aws/python/computer science/sql (296 jobs, 78% High), agile/computer science/engineering (102 jobs, 85% High), and two smaller collaboration/project-management groups (90 and 26 jobs, 73-85% High). The pre-fix acute-care nursing hotspot no longer appears
- **Outputs:** `06_cluster_labels.csv`, `06_outliers.csv`, `06_clusters_tsne.png`, `06_elbow_plot.png`, `06_kdistance_plot.png`, `06_clusters_pca.png`, `06_cluster_profiles.txt`, `06_summary.txt`

---

### Stage 7 — Live Data Pipeline (`notebooks/07_live_pipeline.ipynb`, `src/live_pipeline.py`)
**Status: complete (fetched 2026-10-14). The API budget is fully used, so do NOT re-fetch.** Run with `python -m src.live_pipeline` (~5 s, cache only).
- **Credentials:** from `.env` via python-dotenv. Adzuna needs `app_id` (`ADZUNA_APP_ID`) + `app_key` (`ADZUNA_API_KEY`); an `api_key`-only call returned HTTP 400. Never hardcode or log them. Adzuna puts the app ID in each `redirect_url` (`utm_source`), so pages are scrubbed before they are saved or used
- **API budget:** 25 calls on the free tier, **all 25 used**: 2 health checks (400, then 200) + 23 pages × 50 = 1,150 unique US `it-jobs` postings
  - Every call is logged in `data/raw/adzuna_live/api_calls.json` before it is sent, and `api_get` refuses past `CALL_BUDGET`
  - The health check and pages are cached, so reruns and the notebook make no calls
- **Preprocessing:** Stage 2 `match_description_skills` + vocabulary. `mean_salary` = (min + max) / 2. Exact training tier thresholds (Low ≤ $62,400, Mid ≤ $109,200). State from `location.area` (90% parsed)
  - Output: `data/processed/live_cleaned_jobs.csv` (extra columns: `state`, `salary_is_predicted`)
- **Warehouse:** table `live_job_postings` in `skillmap.db`, same columns and (job, skill) grain as `job_postings`, plus source/fetch_date/has_salary. 2,483 rows, 1,150 jobs. `python -m src.warehouse` rebuilds the db without it
- **Findings:**
  - Snippets of about 500 characters give only 2.0 skills per posting (training 11.1)
  - 1,149 postings have a salary, but **1,092 (95%) are Adzuna estimates** (`salary_is_predicted`)
  - Live tiers: Low 7% / Mid 31% / High 62% (median $123,689)
  - Rules: 0 at 0.05 support, 1 at 0.02 (compliance → security). **0 of the 20 training rules reappear**
  - Stage 5 model: accuracy 0.580, macro F1 0.464, **below the 0.621 always-High score** (an oracle on the evaluation labels, not a training baseline; macro F1 0.255) (advertised salaries only: 0.474, n = 57)
  - Conclusion: confirms that IT pays more, but the free Adzuna data (snippets, estimated salaries, no experience/company size/industry) can't validate the rules or the classifier
- **Outputs:** `07_live_association_rules.csv`, `07_rules_comparison.csv`, `07_live_predictions.csv`, `07_live_summary.txt`

### Stage 8 — The Muse Live Skill Validation (`notebooks/08_muse_pipeline.ipynb`, `src/muse_pipeline.py`)
**Status: complete (fetched 2026-10-14).** Run with `python -m src.muse_pipeline` (~30 s, cache only). Purpose: Stage 7 snippets (2.0 skills per posting) couldn't test rules; The Muse returns full descriptions.
- **API:** `https://www.themuse.com/api/public/jobs`, no key
  - CloudFront returns 403 for generic User-Agents, so requests send `USER_AGENT` ("SkillMap/1.0 (CU Boulder ...)"). Don't spoof a browser
  - Category names are mapped in `MUSE_CATEGORIES`: Data Science → Data Science (only 2 jobs), Engineering → Software Engineering, IT → Computer and IT, Analytics → Data and Analytics
  - Results aren't date-sorted (`descending` doesn't help)
  - Pages are cached in `data/raw/muse_live/pages/`; 76 page calls are logged in `fetch_log.json`
- **Data:** 1,502 fetched → 1,502 unique ids → **1,378 after dropping 124 reposts** (same company, title, description)
  - 813 words and **15.6 skills per posting** (Adzuna 71 / 2.0; training 11.1). 73% published in the 90 days before the fetch
  - **Concentrated:** SpaceX 34%, Bank of America 12%, 115 companies
  - Levels map per `LEVEL_MAP` (Mid Level → Mid-Senior, Senior Level → Senior, ...). No salary
- **Outputs:** `data/processed/muse_cleaned_jobs.csv` (extra column `publication_date`) and warehouse table `muse_job_postings` (one row per posting and `fetch_date`, key (id, fetch_date), `matched_skills` as a JSON array)
- **Snapshots:** new fetches cache pages in `pages/<fetch_date>/` (the 2026-10-14 fetch is directly in `pages/`); the CSV and table upsert by `fetch_date`, so reruns are safe. Default run is cache-only; `--new-snapshot --allow-live-fetch --output-dir <fresh dir outside the repo>` fetches today's (live calls; without `--allow-live-fetch` the guard refuses), `--fetch-date` picks a cached one. `load_snapshot(db, fetch_date, max_per_company)` applies the company cap (`--max-per-company`, default `MAX_PER_COMPANY` = 25, most recent first) in SQL without deleting rows
- **Rule validation:** Apriori (≥ 2 skills, support 0.05) gives 8,246 rules; the top-lift ones are single-employer template text
  - **1 of 20 training rules confirmed** (powerpoint → excel); company-capped at 25 per company: a different 1 of 20 (marketing → sales)
  - 14 of the 17 failures have common consequents (development/design/management) whose maximum possible lift (`muse_max_lift` = 1 / consequent share) is below 2, though still above 1.5, so passing was possible; all 14 have *higher* confidence than in training
  - Takeaway: groupings persist; lift doesn't transfer from all-industry to tech-only
- **Demand vs training tech cluster:** python 31.8% vs 17.3%; sql, c++, ci/cd, kubernetes up; agile 11% vs 17% and aws 7% vs 12% down. Manufacturing/healthcare shifts reflect the employer mix
- **Outputs:** `08_muse_association_rules.csv`, `08_rules_validation.csv` (rule, training_lift, muse_lift, validated, plus support, confidence, max-lift, and company-capped columns), `08_skill_comparison.csv`, `08_muse_summary.txt`

---

### Phase 9 — Dashboard (`scripts/build_dashboard.py`)
**Parked 2026-11-24:** not rebuilt, and nothing in the report or facts depends on it. Run with `python scripts/build_dashboard.py` → `outputs/dashboard.html` (self-contained Plotly, ~5 MB, gitignored). Tabs: association rules, clusters, model results, live trends (by `fetch_date` once ≥ 2 Muse snapshots exist). Reads every number from `skillmap.db` and `outputs/`; hard-codes no metric.

---

### Final Report
**Submission:** `assets/final_report_format/main.tex` (ACM, compiled on Overleaf), numbers from `outputs/mining_facts.md`. `outputs/final_report.md` is the November 1 markdown draft (historical protocol). Original draft: (abstract, dataset, methodology, Q1-Q3 results, discussion, conclusion, IEEE references). It covers the low-support technical rules (Q1), t-SNE and outliers (Q2), the ordinal negative result (Q3), and live validation (Section 4.4: Adzuna + The Muse, both listed in the Section 2 datasets table). The references are 10 standard method papers because the proposal isn't in the repo; swap them in if they differ.

---

## Progress Reporting
After every stage or major task is completed, regenerate `outputs/progress_report.md` in this format (fill in the brackets; keep it concise):

```markdown
## SkillMap Progress Report
**Last Updated:** [date and time]
**Current Stage:** [stage number and name]

### ✅ Completed Stages
- Stage X — [name]: [one line summary of what was built and key output file]

### 🔄 Current Stage Summary
**What was built:** [2-3 sentences]
**Key outputs:** [list of files created]
**Rows/records processed:** [numbers]
**Issues found:** [any problems or decisions needed]

### ⏭ Next Stage
**Stage X — [name]:** [one line on what comes next]

### 📊 Pipeline Health
| Stage | Status | Output File |
|---|---|---|
| Stage 1 — Ingestion | ✅ Complete / ⏳ Pending | outputs/01_summary.txt |
| ... one row per stage 1-6 ... | | |
```

---

## Coding Standards
- Every function must have a docstring
- Use `logging` instead of print statements in `src/` files
- Notebooks should have a markdown cell explaining each step before the code
- All file paths should use `pathlib.Path` not hardcoded strings
- Random seed: always set `random_state=42`

---

## Evaluation Targets Summary

| Metric | Task | Target |
|---|---|---|
| F1-Score | Classification | > 0.75 |
| ROC-AUC | Classification | > 0.80 |
| Silhouette Score | Clustering | > 0.50 |
| Davies-Bouldin Index | Clustering | < 1.0 |
| Lift | Association Mining | > 1.5 |

---

## Milestones

| Phase | Task | Deadline |
|---|---|---|
| Phase 1 | Data Acquisition | Sep 21 |
| Phase 2 | Preprocessing and Cleaning | Sep 28 |
| Phase 3 | Data Warehousing and EDA | Oct 5 |
| Phase 4 | Association Mining and Classification | Oct 19 |
| Phase 5 | Clustering and Outlier Detection | Nov 1 |
| Phase 6 | Evaluation and Visualization | Nov 14 |

---

## How to Use This File with Claude Code

When starting a new session, Claude will automatically read this file and understand the full project context. You can then give direct commands like:

```
implement Stage 2 preprocessing pipeline
```
```
build the association rule mining notebook
```
```
run the classification pipeline and compare all three models
```
```
fix the clustering silhouette score it is below 0.50
```

Claude will follow the pipeline stages, coding standards, and evaluation targets defined above without needing re-explanation each session.