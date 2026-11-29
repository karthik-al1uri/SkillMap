"""Build the report's single-source fact sheet from saved artifacts and a final re-run directory.

Reads only. Every number is printed next to the file it came from. Missing inputs stop the build
rather than being filled in. Run:
    python -B -m scripts.build_final_facts --root . --run-dir outputs/final_run_2026-11-24 \
        --out outputs/mining_facts.md
"""
import argparse
import ast
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def sha256(path):
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find(pattern, text, source, group=1):
    """Return a regex group from saved text, failing loudly when the line is absent."""
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        raise ValueError(f"Pattern {pattern!r} not found in {source}")
    return match.group(group)


class Facts:
    """Accumulate Markdown lines and the files they cite."""

    def __init__(self, root):
        self.root, self.lines, self.sources = root, [], {}

    def rel(self, path):
        """Record a source file and return its repository-relative path."""
        path = Path(path).resolve()
        name = str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)
        self.sources[name] = path
        return name

    def add(self, text="", source=None):
        """Append one fact line, tagged with its source when given."""
        self.lines.append(f"{text} — `{self.rel(source)}`" if source else text)


def data_section(f, root, run):
    """Cohort, warehouse and label facts."""
    f.add("## Data and labels")
    cleaned = root / "data/processed/cleaned_jobs.csv"
    from src.preprocessing import load_cleaned_jobs
    jobs = load_cleaned_jobs(cleaned)
    n_skills = jobs.matched_skills.map(len)
    f.add(f"- Retained jobs: {len(jobs):,}; mean matched skills {n_skills.mean():.2f}; jobs with zero skills {int((n_skills == 0).sum())}", cleaned)
    db = root / "data/processed/skillmap.db"
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("v_jobs", "job_postings", "live_job_postings", "muse_job_postings")}
        dates = conn.execute("SELECT fetch_date, COUNT(*) FROM muse_job_postings GROUP BY 1 ORDER BY 1").fetchall()
    f.add(f"- Warehouse: v_jobs {counts['v_jobs']:,}; job_postings fact rows {counts['job_postings']:,}; "
          f"live_job_postings {counts['live_job_postings']:,}; muse_job_postings {counts['muse_job_postings']:,} "
          f"(by fetch_date: {', '.join(f'{d} {n:,}' for d, n in dates)})", db)
    for name in ("live_cleaned_jobs.csv", "muse_cleaned_jobs.csv"):
        path = root / "data/processed" / name
        live = pd.read_csv(path, usecols=["matched_skills"]).matched_skills.fillna("[]").map(ast.literal_eval)
        f.add(f"- {name}: {len(live):,} postings; mean matched skills {live.map(len).mean():.2f}", path)
    before_after = root / "outputs/phase6_before_after.md"
    ba = before_after.read_text()
    f.add(f"- Extraction fix before/after: mean skills {find(r'Mean matched skills per job \| — \| ([\d.]+ \| [\d.]+)', ba, before_after)}; "
          f"general rules {' → '.join(re.search(r'Association rules\*\*.*?\*\*(\d+)\*\* \| \*\*(\d+)\*\*', ba).groups())}", before_after)
    s2 = root / "outputs/02_summary.txt"
    text2 = s2.read_text()
    f.add(f"- Preprocessing drops: non-USD {find(r'non-USD currency: +(\d+)', text2, s2)}; salary outside $10k-$1M "
          f"{find(r'outside \[.*?\]: +([\d,]+)', text2, s2)}; reposts {find(r'same company/title/description/salary\): ([\d,]+)', text2, s2)}; "
          f"skills-source jobs {find(r'^Jobs with skills: ([\d,]+)', text2, s2)}", s2)
    dq_path = run / "data_quality/data_quality.json"
    dq = json.loads(dq_path.read_text())
    s, o = dq["salary"], dq["overlap_historical_split_80_20_seed42"]["normalized_description"]
    f.add(f"- Raw postings {s['raw_rows']:,}; missing normalized salary {s['raw_missing_normalized']:,}; "
          f"vendor-vs-formula mismatches over 1 cent {s['vendor_vs_midpoint_mismatches_over_1cent']} of {s['vendor_vs_midpoint_comparable']:,}", dq_path)
    f.add(f"- Tier cutoffs {s['saved_salary_exact_tercile_thresholds']}; tier counts {s['tier_counts']}; "
          f"High base rate {s['tier_counts']['High'] / s['cleaned_rows']:.4f}", dq_path)
    f.add(f"- Normalized-description repeats: {o['repeated_groups']} groups, {o['excess_rows']} excess rows; "
          f"{o['test_rows_with_train_group']} historical test rows share a group with training", dq_path)
    f.add()


def association_section(f, root, run):
    """Rule counts and the two rule views."""
    f.add("## Association rules (support ≥ 0.05, confidence > 0.5, lift > 1.5)")
    summary = root / "outputs/04_summary.txt"
    text = summary.read_text()
    itemsets = re.findall(r"^Frequent itemsets: ([\d,]+)", text, re.MULTILINE)
    rules = re.findall(r"^Rules passing filters: ([\d,]+)", text, re.MULTILINE)
    if len(itemsets) < 2 or len(rules) < 2:
        raise ValueError(f"Expected all-jobs and High-tier counts in {summary}")
    f.add(f"- All jobs: {itemsets[0]} frequent itemsets, {rules[0]} rules; High-tier jobs: {itemsets[1]} itemsets, {rules[1]} rules", summary)
    f.add(f"- Graph: {find(r'^Skills: (\d+), edges', text, summary)} skills, {find(r'edges \(pairs in >= 5% of jobs\): (\d+)', text, summary)} edges", summary)
    f.add(f"- Most connected skills: {find(r'^Most connected skills: (.+)$', text, summary)}", summary)
    pair = find(r"^ +python \+ sql +(\d+) +([\d.]+)", text, summary, 0).split()
    f.add(f"- Most common technical pair python + sql: {pair[3]} jobs, support {pair[4]} (below the 0.02 low-support pass)", summary)
    rv = run / "rule_views"
    report = json.loads((rv / "report.json").read_text())
    f.add(f"- Rule-view population: {report['population']}; technical-only rules: {report['views']['technical_only_rows']}", rv / "report.json")
    for name, title in (("top10_lift.csv", "Top 10 rules by lift"), ("top5_high_tier.csv", "Top 5 rules by High-tier share")):
        table = pd.read_csv(rv / name)
        f.add(f"\n{title}", rv / name)
        f.add("\n| Rule | Support | Confidence | Lift | Jobs | High share |\n|---|---:|---:|---:|---:|---:|")
        for _, r in table.iterrows():
            f.add(f"| {r.antecedents} → {r.consequents} | {r.support:.4f} | {r.confidence:.4f} | {r.lift:.4f} | {int(r.jobs_with_itemset):,} | {r.high_tier_rate:.4f} |")
    f.add()


def classification_section(f, root, run):
    """Training-CV-only primary result, then the historical exploratory table."""
    f.add("## Classification")
    path, design_path = run / "classifier/report.json", run / "classifier/frozen_design.json"
    r, d = json.loads(path.read_text()), json.loads(design_path.read_text())
    f.add("Primary (training-CV-only selection, description-grouped outer fold 0):")
    f.add(f"- Train/test jobs {d['outer_train_rows']:,} / {d['outer_test_rows']:,}; outer group overlap {d['outer_group_overlap']}; "
          f"test-ID SHA-256 {d['outer_test_job_id_sha256'][:16]}…", design_path)
    f.add(f"- Inner-CV mean macro F1: " + "; ".join(f"{row['candidate']} {row['mean_f1_macro']:.6f}" for row in r["cv_rows"])
          + f"; selected {r['winner']}", path)
    m, ci = r["outer_metrics"], r["bootstrap"]["intervals"]
    def band(key):
        return f"[{ci[key]['lower_2.5']:.6f}, {ci[key]['upper_97.5']:.6f}]"
    f.add(f"- Test macro F1 {m['f1_macro']:.6f} {band('f1_macro')}; ROC-AUC {m['roc_auc_ovr_macro']:.6f} {band('roc_auc_ovr_macro')}; "
          f"accuracy {m['accuracy']:.6f} {band('accuracy')} (95% description-group bootstrap, {r['bootstrap']['repetitions']} reps, seed {r['bootstrap']['seed']})", path)
    pc = m["f1_per_class"]
    f.add(f"- Per-class F1: Low {pc['Low']:.6f} {band('f1_Low')}; Mid {pc['Mid']:.6f} {band('f1_Mid')}; High {pc['High']:.6f} {band('f1_High')}", path)
    f.add(f"- Confusion (rows actual, cols predicted, Low/Mid/High): {m['confusion_matrix']}", path)
    f.add(f"- Targets: macro F1 > 0.75 {'MET' if m['f1_macro'] > .75 else 'MISSED'}; ROC-AUC > 0.80 {'MET' if m['roc_auc_ovr_macro'] > .8 else 'MISSED'}")
    hist = run / "nb05_run/05_classification_results.csv"
    table = pd.read_csv(hist)
    f.add("\nEarlier exploratory six-model table, re-run with the current code (stratified 80/20; the test split was inspected during "
          "development, so these are not an untouched evaluation)", hist)
    f.add("\n| Model | Macro F1 | F1 Low | F1 Mid | F1 High | ROC-AUC | Accuracy | Train-CV F1 |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in table.iterrows():
        f.add(f"| {row.model} | {row.f1_macro:.4f} | {row.f1_low:.4f} | {row.f1_mid:.4f} | {row.f1_high:.4f} | {row.roc_auc_ovr:.4f} | {row.accuracy:.4f} | {row.cv_f1_macro:.4f} |")
    picked = table.loc[table.selected_by_training_cv.astype(bool), "model"].tolist()
    f.add(f"- Model chosen by training CV in the re-run: {', '.join(picked)}", hist)
    saved_path = root / "outputs/05_classification_results.csv"
    saved = pd.read_csv(saved_path).set_index("model")
    diffs = [f"{m}: macro F1 {saved.loc[m, 'f1_macro']:.4f}, Mid F1 {saved.loc[m, 'f1_mid']:.4f}, ROC-AUC {saved.loc[m, 'roc_auc_ovr']:.4f}"
             for m in table.model if any(abs(saved.loc[m, c] - table.set_index('model').loc[m, c]) > 1e-9 for c in ("f1_macro", "f1_mid", "roc_auc_ovr"))]
    f.add(f"- Saved November 1 values that differ from the re-run: {'; '.join(diffs) or 'none'} (Nov 1 code; the Nov 15 refactor "
          "changed fits to one thread and rebuilt the text pipeline)", saved_path)
    s5 = run / "nb05_run/05_summary.txt"
    f.add(f"- {find(r'^(Ordinal Ridge \(mord\) predicts Mid for .+)$', s5.read_text(), s5)}", s5)
    f.add()


def clustering_section(f, root, run):
    """Saved K-Means/DBSCAN scores, robustness sweep and outliers."""
    f.add("## Clustering and outliers")
    summary = root / "outputs/06_summary.txt"
    text = summary.read_text()
    k3 = find(r"^ 3 +[\d.]+ +([-\d.]+) +([-\d.]+)", text, summary, 0).split()
    f.add(f"- K-Means k=3 (highest silhouette of k=3..10): silhouette {k3[2]}, Davies-Bouldin {k3[3]}", summary)
    db = find(r"^(2\.8284 .*)$", text, summary).split()
    f.add(f"- DBSCAN eps 2.83, min_samples 20: {db[1]} clusters, noise {float(db[2]):.1%}, largest cluster {float(db[3]):.1%} of clustered jobs, "
          f"silhouette {db[4]}, Davies-Bouldin {db[5]}", summary)
    f.add(f"- TF-IDF → SVD(10) sensitivity: silhouette {find(r'^TF-IDF -> SVD\(10\) -> L2 +\d+ +([\d.]+)', text, summary)}", summary)
    f.add(f"- PCA 2D explains {find(r'^PCA 2D explains ([\d.]+)% of variance', text, summary)}% of variance", summary)
    rob = run / "cluster_robustness/summary.csv"
    s = pd.read_csv(rob)
    best = s.loc[s.mean_cosine_silhouette_representation.idxmax()]
    f.add(f"- Robustness sweep (6,000-job sample; binary and SVD+L2; k 3/5/7; seeds 42-44): best mean cosine silhouette "
          f"{best.mean_cosine_silhouette_representation:.4f} ({best.representation}, k={int(best.k)}); minimum pairwise seed ARI "
          f"per setting {s.min_pairwise_seed_ari.min():.3f}-{s.min_pairwise_seed_ari.max():.3f}", rob)
    f.add(f"- Silhouette > 0.50 MISSED by every tested setting; Davies-Bouldin < 1.0 met only by DBSCAN")
    profiles = re.findall(r"^ ?(-?\d) (.+?) +([\d,]+) jobs +mean \$ +([\d,]+) +High (\d+)%", text, re.MULTILINE)
    if len(profiles) < 3:
        raise ValueError(f"Cluster profiles not found in {summary}")
    for label, name, n, mean, high in profiles:
        f.add(f"- K-Means cluster {label} {name.strip()}: {n} jobs, mean salary ${mean}, High share {high}%", summary)
    f.add(f"- Isolation Forest: {find(r'^Flagged (\d+) of', text, summary)} flagged; Spearman with skill count "
          f"{find(r'^n_matched_skills +([\d.]+)', text, summary)}; flagged mean skills "
          f"{find(r'flagged \(main\) +\d+ +([\d.]+)', text, summary)}", summary)
    f.add()


def live_section(f, lives, root=None, run=None):
    """Cached Adzuna and Muse validation, one block per validate_cached_live report."""
    f.add("## Cached external validation (fixed historical predictions and rules; no refit)")
    if not lives:
        f.add("- NOT INCLUDED: no --live directory given\n")
        return
    adzuna_done = False
    for live in lives:
        path = Path(live).resolve(strict=True) / "report.json"
        r = json.loads(path.read_text())
        date = r["source_status"]["fetch_date"]
        if not adzuna_done:
            a = r["adzuna"]
            oracle, majority = a["comparators"]["observed_majority_oracle"], a["comparators"]["historical_training_majority"]
            b = a["bootstrap"]
            f.add(f"- Adzuna (n={a['n']:,}, {b['employer_groups']} employers): accuracy {a['accuracy']:.6f} "
                  f"[{b['accuracy']['low']:.6f}, {b['accuracy']['high']:.6f}], macro F1 {a['macro_f1']:.6f} "
                  f"[{b['macro_f1']['low']:.6f}, {b['macro_f1']['high']:.6f}] (employer bootstrap, {b['replicates']} reps)", path)
            f.add(f"- Adzuna per-class F1: " + ", ".join(f"{k} {v:.6f}" for k, v in a["per_class_f1"].items()), path)
            f.add(f"- Always-High (evaluation-label oracle, not a training baseline): accuracy {oracle['accuracy']:.6f}, macro F1 {oracle['macro_f1']:.6f}; "
                  f"training-majority Low: accuracy {majority['accuracy']:.6f}, macro F1 {majority['macro_f1']:.6f}; "
                  f"actual tiers {oracle['actual_counts']}; ROC-AUC unavailable ({a['roc_auc']['reason']})", path)
            f.add("- Adzuna by salary label: " + "; ".join(f"{k} n={v['n']:,} accuracy {v['accuracy']:.6f} macro F1 {v['macro_f1']:.6f}"
                                                    for k, v in a["salary_label_subgroups"].items()), path)
            adzuna_done = True
            s7 = root / "outputs/07_live_summary.txt"
            f.add(f"- Adzuna rule transfer: {find(r'(\d+ of the 20 top training rules reappear in the live data)', s7.read_text(), s7)}", s7)
        for key, label in (("muse_uncapped", "uncapped"), ("muse_company_capped", "capped at 25 per company")):
            m = r[key]
            f.add(f"- Muse {date} {label}: {m['eligible_postings']:,} eligible of {m['all_postings']:,}; "
                  f"{m['primary_confirmed']}/20 confirmed at support 0.05 ({', '.join(m['confirmed_primary_rules']) or 'none'}); "
                  f"{m['sensitivity_confirmed']}/20 at the 0.02 sensitivity", path)
    failed = sorted(run.glob("muse_fetch_*_failed/fetch_log.json")) if run else []
    for log_path in failed:
        attempts = [e for e in json.loads(log_path.read_text()) if e.get("fetch_date")]
        statuses = sorted({str(e["status"]) for e in attempts})
        f.add(f"- Failed Muse snapshot {attempts[0]['fetch_date']}: {len(attempts)} requests "
              f"({', '.join(e['category'] for e in attempts)}), HTTP status {', '.join(statuses)}; no postings", log_path)
        retest_path = log_path.parent / "retest.json"
        if retest_path.exists():
            retest = json.loads(retest_path.read_text())
            f.add(f"- Retest {retest['date']} ({retest['method']}): {retest['result']}. {retest['conclusion']}", retest_path)
        f.add("- All Muse results above come from the single 2026-10-14 snapshot")
    f.add()


def lineage_section(f, run):
    """Salary-lineage export, run twice."""
    f.add("## Salary lineage")
    a, b = run / "salary_lineage_a", run / "salary_lineage_b"
    manifest = json.loads((a / "manifest.v1.json").read_text())
    same = all(sha256(p) == sha256(b / p.name) for p in a.iterdir())
    f.add(f"- {manifest['linked_rows']:,} of {manifest['rows']:,} jobs linked to source records; two exports byte-identical: {same}", a / "manifest.v1.json")
    f.add()


def main(argv=None):
    """Write the fact sheet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--live", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root, run = args.root.resolve(strict=True), args.run_dir.resolve(strict=True)
    f = Facts(root)
    f.add("# SkillMap mining facts")
    f.add(f"\nGenerated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `scripts/build_final_facts.py`. "
          "This file is the single source for report numbers. Each line names the file it came from; "
          "a durable copy of the run directory is kept in `../SkillMap-extras/final_run_2026-11-24/`.\n")
    data_section(f, root, run)
    association_section(f, root, run)
    classification_section(f, root, run)
    clustering_section(f, root, run)
    live_section(f, args.live, root, run)
    lineage_section(f, run)
    f.add("## Source hashes\n\n| File | SHA-256 |\n|---|---|")
    for name, path in sorted(f.sources.items()):
        f.add(f"| `{name}` | `{sha256(path)[:16]}…` |")
    args.out.write_text("\n".join(f.lines) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
