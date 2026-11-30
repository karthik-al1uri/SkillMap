"""SkillMap Stage 2 — cleaning, skill extraction, salary imputation, and salary tiering.

Builds `data/processed/cleaned_jobs.csv` from the LinkedIn Job Postings 2023-2024
dataset (`data/raw/linkedin_postings/`), plus a cleaned per-job skill list from the
1.3M LinkedIn Jobs & Skills dataset for later association mining, and benchmarks
the salary tiers against the Data Science Salaries dataset.

Postings only carry 35 coarse job-function categories as skills, so the top
TOP_N_SKILLS skills from the 1.3M dataset, plus the technical FORCED_SKILLS, are used as
a vocabulary and matched against each posting's description to produce `matched_skills`.

Run from the project root with:
    python -m src.preprocessing
"""
import ast
import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RANDOM_STATE = 42

# Matches how the dataset's own `normalized_salary` column is computed.
PAY_PERIOD_TO_ANNUAL = {
    "HOURLY": 2080,
    "WEEKLY": 52,
    "BIWEEKLY": 26,
    "MONTHLY": 12,
    "YEARLY": 1,
}

# Annual salaries outside this range are treated as data-entry errors and dropped
# (e.g. $0, hourly rates entered as yearly, or $535M). Set either bound to None to disable.
MIN_PLAUSIBLE_SALARY = 10_000
MAX_PLAUSIBLE_SALARY = 1_000_000

TOP_N_SKILLS = 200

# Technical skills always added to the vocabulary, whatever their frequency in linkedin_jobs.
FORCED_SKILLS = [
    "python", "sql", "java", "javascript", "r", "scala", "c++", "go", "rust", "kotlin",
    "swift", "bash", "typescript",
    "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn", "nlp",
    "computer vision", "llm", "transformers",
    "spark", "hadoop", "kafka", "airflow", "dbt", "pandas", "numpy", "tableau", "power bi", "looker",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd",
    "postgresql", "mysql", "mongodb", "redis", "snowflake", "bigquery",
    "git", "linux", "rest api", "agile", "scrum",
]

EXTRA_SKILL_FORMS = {
    "go": ["golang"],
    "nlp": ["natural language processing"],
    "llm": ["llms", "large language model", "large language models"],
    "scikit-learn": ["sklearn"],
    "power bi": ["powerbi"],
    "aws": ["amazon web services"],
    "azure": ["microsoft azure"],
    "gcp": ["google cloud", "google cloud platform"],
    "kubernetes": ["k8s"],
    "ci/cd": ["cicd", "ci cd", "continuous integration"],
    "postgresql": ["postgres"],
    "mongodb": ["mongo db"],
    "bigquery": ["big query"],
    "git": ["github", "gitlab"],
    "rest api": ["rest apis", "restful api", "restful apis", "restful services", "restful web services"],
}

# Skills that are also everyday words ("go", "swift", "spark"), letters ("r"), or other
# jobs' jargon (electrical "transformers", HVAC "airflow", dialectical behavior therapy
# "dbt") only count when listed next to, or near, other technical terms.
_LANGUAGES = (r"(?:python|java|javascript|typescript|c\+\+|c#|ruby|rust|scala|kotlin|swift|sql|sas|"
              r"stata|matlab|spss|julia|perl|php|bash|golang|node(?:\.js)?)")
_DATA_STACK = (r"(?:python|sql|scala|spark|hadoop|hive|kafka|airflow|dbt|etl|elt|dags?|snowflake|"
               r"databricks|redshift|bigquery|looker|big\s*data|data\s*pipelines?|data\s*warehous\w*|"
               r"data\s*model\w*|analytics\s*engineer\w*|orchestration)")
_ML_STACK = (r"(?:nlp|natural\s*language|llms?|large\s*language|pytorch|tensorflow|bert|gpt|hugging\s*face|"
             r"deep\s*learning|machine\s*learning|attention|generative\s*ai|gen\s*ai)")


def _listed_with(term: str, peers: str) -> str:
    """Regex for `term` appearing in a list next to one of `peers` ("python, r", "go / java")."""
    sep = r"\s*(?:,|/|;|\bor\b|\band\b)\s*"
    return (rf"(?<![a-z0-9]){peers}{sep}{term}(?![a-z0-9&+#\-])"
            rf"|(?<![a-z0-9&]){term}{sep}{peers}")


def _near(term: str, context: str, window: int = 80) -> str:
    """Regex for `term` within `window` characters of `context` in the same sentence."""
    bounded = rf"(?<![a-z0-9]){term}(?![a-z0-9])"
    context = rf"(?<![a-z0-9]){context}(?![a-z0-9])"
    return rf"{context}[^.]{{0,{window}}}?{bounded}|{bounded}[^.]{{0,{window}}}?{context}"


SKILL_PATTERNS = {
    "r": _listed_with("r", _LANGUAGES)
         + r"|(?<![a-z0-9])(?:r\s*programming|r\s*language|r\s*studio|rstudio|r\s*shiny|tidyverse|ggplot2?)(?![a-z0-9])",
    "go": _listed_with("go", _LANGUAGES) + r"|(?<![a-z0-9])(?:golang|go\s*(?:programming|language|lang))(?![a-z0-9])",
    "rust": _listed_with("rust", _LANGUAGES)
            + r"|(?<![a-z0-9])rust\s*(?:programming|language|lang)(?![a-z0-9])"
            + "|" + _near("rust", r"(?:c\+\+|golang|systems\s*programming|webassembly)"),
    "swift": _listed_with("swift", _LANGUAGES)
             + r"|(?<![a-z0-9])(?:swiftui|swift\s*(?:programming|language))(?![a-z0-9])"
             + "|" + _near("swift", r"(?:ios|xcode|objective[\s\-]*c|cocoa|macos)"),
    "spark": r"(?<![a-z0-9])(?:apache\s*spark|pyspark|spark\s*(?:sql|streaming))(?![a-z0-9])"
             + "|" + _near("spark", _DATA_STACK),
    "airflow": r"(?<![a-z0-9])apache\s*airflow(?![a-z0-9])|" + _near("airflow", _DATA_STACK),
    "dbt": r"(?<![a-z0-9])(?:data\s*build\s*tool|dbt\s*(?:cloud|core|labs))(?![a-z0-9])|" + _near("dbt", _DATA_STACK),
    "transformers": r"(?<![a-z0-9])hugging\s*face\s*transformers(?![a-z0-9])|" + _near("transformers?", _ML_STACK),
    # Phase 6: "driving" only as a driving requirement, not "driving sales/results/innovation".
    "driving": r"(?<![a-z0-9])(?:safe|defensive|commercial|truck|forklift|clean|good|acceptable)\s+driving(?![a-z0-9])"
               r"|(?<![a-z0-9])driving\s+(?:record|history|abstract|experience|test|privileges|licen[cs]e)(?![a-z0-9])"
               + "|" + _near("driving", r"(?:driver'?s?|licen[cs]e|vehicles?|cars?|trucks?|vans?|cdl|mvr|miles)", 40),
    # Phase 6: the soft skill, not "our organization" / "the organization".
    "organization": r"(?<![a-z0-9])organi[sz]ation(?:al)?(?:\s+(?:and|&)\s+[a-z\-]+)?\s+(?:skills|abilit(?:y|ies))"
                    r"|(?<![a-z0-9])(?:strong|excellent|good|great|exceptional|outstanding|superb|superior|solid|"
                    r"effective|keen)\s+organi[sz]ation(?:al)?(?![a-z0-9])"
                    + "|" + _listed_with("organi[sz]ation",
                                         r"(?:communication|interpersonal|analytical|prioritization|multi-?\s*tasking|planning)"),
}

# Phase 6: phrases where a skill word has another meaning; they are blanked before matching that skill.
SKILL_EXCLUSIONS = {
    "supervision": r"(?<![a-z0-9])under\s+(?:the\s+)?(?:[a-z]+\s+)?supervision"
                   r"|(?<![a-z0-9])(?:minimal|minimum|limited|little|no|close|moderate|general|immediate|without)\s+supervision",
    "security": r"(?<![a-z0-9])social\s+security",
    "reporting": r"(?<![a-z0-9])reporting\s+(?:directly\s+)?to(?![a-z0-9])",
    "excel": r"(?<![a-z0-9])(?:to|you|will|can|could|who|they|we)\s+excel(?![a-z0-9])"
             r"|(?<![a-z0-9])excel\s+(?:at|in|as)(?![a-z0-9])",
}

# Frequent linkedin_jobs "skills" that are benefits or legal boilerplate, not skills.
EXCLUDED_TERMS = {
    "paid time off", "401k", "life insurance", "dental insurance", "vision insurance",
    "health insurance", "equal opportunity employer",
    # Mostly match description boilerplate ("medical, dental, vision", "hiring manager",
    # EEO statements) rather than a skill requirement.
    "medical", "vision", "diversity", "hiring",
    # Benefits and hiring conditions that enter the top 200.
    "paid holidays", "tuition reimbursement", "employee assistance program", "dental",
    "weekly pay", "medical benefits", "dental benefits", "vision benefits", "medical insurance",
    "401(k) plan", "401k retirement plan", "disability insurance", "referral bonus",
    "flexible schedule", "background check", "diversity and inclusion", "inclusion",
    # Everyday words that match far more often than the Microsoft product they stand for.
    "word", "outlook",
}

# Merged so near-duplicates do not produce trivial rules such as communication skills -> communication.
SKILL_SYNONYMS = {
    "communication skills": "communication",
    "leadership skills": "leadership",
    "problemsolving skills": "problem solving",
    "problem solving skills": "problem solving",
    "microsoft office suite": "microsoft office",
    "microsoft excel": "excel",
    "high school diploma or equivalent": "high school diploma",
    "high school diploma or ged": "high school diploma",
    "bls certification": "bls",
    "cpr certification": "cpr",
    "valid driver's license": "driver's license",
    "retail experience": "retail",
    "organizational skills": "organization",
}

# A spelling variant is searched for only if it accounts for at least this share of its
# skill's job count, which drops rare typos such as "micro soft office".
MIN_VARIANT_SHARE = 0.01

TIER_QUANTILES = (1 / 3, 2 / 3)
TIER_LABELS = ["Low", "Mid", "High"]

OUTPUT_COLUMNS = [
    "job_id", "job_title", "company_name", "location", "experience_level",
    "industry", "skills_list", "matched_skills", "normalized_salary", "salary_tier",
]
LIST_COLUMNS = ["skills_list", "matched_skills"]

POSTINGS_COLUMNS = [
    "job_id", "title", "company_name", "location", "formatted_experience_level",
    "min_salary", "max_salary", "med_salary", "pay_period", "currency", "normalized_salary",
    "description", "skills_desc",
]
# A job ad reposted under several job_ids (often one per city) is kept once.
DUPLICATE_POSTING_KEYS = ["company_name", "title", "description", "normalized_salary"]

SALARY_COLUMNS = ["min_salary", "max_salary", "med_salary", "pay_period", "currency"]

DS_EXPERIENCE_MAP = {
    "EN": "Entry level",
    "MI": "Associate",
    "SE": "Mid-Senior level",
    "EX": "Director",
}


def find_project_root(start: Path = None) -> Path:
    """Return the first directory at or above `start` that contains both requirements.txt and src/."""
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "requirements.txt").is_file() and (candidate / "src").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate project root (no folder with requirements.txt and src/ above cwd).")


def clean_skill_list(skills) -> list:
    """Lowercase, strip, and de-duplicate an iterable of skills, preserving first-seen order."""
    seen = {}
    for skill in skills:
        if not isinstance(skill, str):
            continue
        cleaned = " ".join(skill.lower().split())
        if cleaned:
            seen.setdefault(cleaned, None)
    return list(seen)


def load_postings(raw_dir: Path) -> pd.DataFrame:
    """Load the main postings table (one row per job_id) with the columns Stage 2 needs."""
    path = raw_dir / "linkedin_postings" / "postings.csv"
    df = pd.read_csv(path, usecols=POSTINGS_COLUMNS, low_memory=False)
    logger.info("Loaded %s: %d rows", path.name, len(df))
    return df


def attach_salaries(df: pd.DataFrame, raw_dir: Path) -> tuple:
    """Left-join jobs/salaries.csv on job_id, filling salary fields missing from postings.

    Returns the joined frame and the number of salary values filled from salaries.csv.
    """
    salaries = pd.read_csv(raw_dir / "linkedin_postings" / "jobs" / "salaries.csv",
                           usecols=["job_id", *SALARY_COLUMNS])
    salaries = salaries.drop_duplicates("job_id")
    merged = df.merge(salaries, on="job_id", how="left", suffixes=("", "_sal"))
    filled = 0
    for col in SALARY_COLUMNS:
        before = merged[col].isna().sum()
        merged[col] = merged[col].combine_first(merged[f"{col}_sal"])
        filled += int(before - merged[col].isna().sum())
    merged = merged.drop(columns=[f"{c}_sal" for c in SALARY_COLUMNS])
    logger.info("Joined salaries.csv: %d salary values filled", filled)
    return merged, filled


def attach_skills(df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Add a `skills_list` column of skill names per job from jobs/job_skills.csv + mappings/skills.csv."""
    base = raw_dir / "linkedin_postings"
    job_skills = pd.read_csv(base / "jobs" / "job_skills.csv")
    skill_map = pd.read_csv(base / "mappings" / "skills.csv")
    named = job_skills.merge(skill_map, on="skill_abr", how="left")
    lists = named.groupby("job_id")["skill_name"].agg(clean_skill_list).rename("skills_list")
    out = df.merge(lists, on="job_id", how="left")
    out["skills_list"] = out["skills_list"].apply(lambda v: v if isinstance(v, list) else [])
    logger.info("Attached skills: %d jobs have at least one skill",
                int((out["skills_list"].str.len() > 0).sum()))
    return out


def attach_industries(df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Add an `industry` column (industry names joined with '; ') from job_industries + mappings."""
    base = raw_dir / "linkedin_postings"
    job_ind = pd.read_csv(base / "jobs" / "job_industries.csv")
    ind_map = pd.read_csv(base / "mappings" / "industries.csv")
    named = job_ind.merge(ind_map, on="industry_id", how="left").dropna(subset=["industry_name"])
    joined = (named.groupby("job_id")["industry_name"]
              .agg(lambda names: "; ".join(sorted(set(n.strip() for n in names))))
              .rename("industry"))
    out = df.merge(joined, on="job_id", how="left")
    out["industry"] = out["industry"].fillna("Unknown")
    logger.info("Attached industries: %d jobs have an industry", int((out["industry"] != "Unknown").sum()))
    return out


def normalize_titles(df: pd.DataFrame) -> pd.DataFrame:
    """Create `job_title` as the lowercased, whitespace-collapsed posting title."""
    out = df.copy()
    out["job_title"] = out["title"].astype(str).str.lower().str.split().str.join(" ")
    return out


def annualize_salary(df: pd.DataFrame) -> tuple:
    """Fill `normalized_salary` from min/max/med salary and pay_period where it is missing.

    The annual amount is the min/max midpoint (or med_salary when no range is given)
    times the pay_period multiplier: hourly x 2080, weekly x 52, biweekly x 26,
    monthly x 12, yearly x 1. Returns the frame and the number of values filled.
    """
    out = df.copy()
    midpoint = out[["min_salary", "max_salary"]].mean(axis=1).fillna(out["med_salary"])
    multiplier = out["pay_period"].str.upper().map(PAY_PERIOD_TO_ANNUAL)
    computed = midpoint * multiplier
    before = out["normalized_salary"].isna().sum()
    out["normalized_salary"] = out["normalized_salary"].combine_first(computed)
    filled = int(before - out["normalized_salary"].isna().sum())
    logger.info("Annualized salary: %d missing normalized_salary values filled from pay_period", filled)
    return out, filled


def filter_salary_rows(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Drop rows with no salary, non-USD rows, and implausible annual salaries; record counts in `stats`."""
    out = df[~(df["normalized_salary"].isna() & df["min_salary"].isna())]
    stats["dropped_no_salary"] = len(df) - len(out)

    non_usd = out["currency"].notna() & (out["currency"] != "USD")
    stats["dropped_non_usd"] = int(non_usd.sum())
    stats["non_usd_currencies"] = out.loc[non_usd, "currency"].value_counts().to_dict()
    out = out[~non_usd]

    implausible = pd.Series(False, index=out.index)
    if MIN_PLAUSIBLE_SALARY is not None:
        implausible |= out["normalized_salary"] < MIN_PLAUSIBLE_SALARY
    if MAX_PLAUSIBLE_SALARY is not None:
        implausible |= out["normalized_salary"] > MAX_PLAUSIBLE_SALARY
    stats["dropped_implausible_salary"] = int(implausible.sum())
    out = out[~implausible]

    logger.info("Salary filter: -%d no salary, -%d non-USD, -%d implausible -> %d rows",
                stats["dropped_no_salary"], stats["dropped_non_usd"],
                stats["dropped_implausible_salary"], len(out))
    return out.copy()


def drop_duplicate_postings(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Keep one row per reposted job ad: same company, title, description, and salary.

    The same ad is often posted under several job_ids (e.g. once per city). Left in,
    these copies land on both sides of a train/test split and inflate model scores.
    """
    out = df.drop_duplicates(subset=DUPLICATE_POSTING_KEYS, keep="first")
    stats["dropped_duplicate_postings"] = len(df) - len(out)
    logger.info("Dropped %d duplicate postings (same %s)", stats["dropped_duplicate_postings"],
                ", ".join(DUPLICATE_POSTING_KEYS))
    return out.copy()


def impute_salary_by_experience(df: pd.DataFrame) -> tuple:
    """Fill missing `normalized_salary` with the median for the row's experience_level.

    Rows whose group has no known salary fall back to the overall median.
    Returns the frame and the number of values imputed.
    """
    out = df.copy()
    missing = out["normalized_salary"].isna()
    group_median = out.groupby("experience_level")["normalized_salary"].transform("median")
    out["normalized_salary"] = (out["normalized_salary"]
                                .fillna(group_median)
                                .fillna(out["normalized_salary"].median()))
    imputed = int(missing.sum())
    logger.info("Imputed %d missing salaries by experience_level median", imputed)
    return out, imputed


def assign_salary_tier(salary: pd.Series) -> tuple:
    """Bin salaries into Low / Mid / High at the 33rd and 66th percentiles.

    Returns the tier Series and the (p33, p66) thresholds.
    """
    p33, p66 = salary.quantile(list(TIER_QUANTILES)).tolist()
    tiers = pd.cut(salary, bins=[-np.inf, p33, p66, np.inf], labels=TIER_LABELS)
    return tiers.astype(str), (p33, p66)


def skill_key(skill: str) -> str:
    """Return a spelling-insensitive key for a skill (letters, digits, and + # only)."""
    return re.sub(r"[^a-z0-9+#]", "", skill.lower())


def clean_skill_form(skill: str) -> str:
    """Strip leading bullets/symbols and trailing punctuation from a raw skill string."""
    skill = re.sub(r"^[^a-z0-9]+|[^a-z0-9+#]+$", "", skill.lower())
    return " ".join(skill.split())


def build_skill_vocabulary(jobs_skills: pd.DataFrame, top_n: int = TOP_N_SKILLS) -> pd.DataFrame:
    """Return the `top_n` most common skills in `jobs_skills` after merging variants.

    Raw skills are grouped when they differ only in spacing or punctuation (e.g. "problem
    solving", "problemsolving", "* problem solving.") or are listed in SKILL_SYNONYMS.
    Skills in EXCLUDED_TERMS are removed. Each skill is named after its most frequent
    form, and job counts are summed across its variants.

    FORCED_SKILLS are then added (see add_forced_skills), so the vocabulary can hold more
    than `top_n` skills.

    Columns: skill, job_count, n_variants, forms (the spellings searched for in text),
    forced (True for FORCED_SKILLS), pattern (the regex searched for; SKILL_PATTERNS
    overrides the one built from forms).
    """
    counts = jobs_skills["skills_list"].explode().value_counts()
    variants = counts.rename("job_count").rename_axis("raw").reset_index()
    variants["form"] = variants["raw"].map(clean_skill_form)
    variants["key"] = variants["form"].map(skill_key)
    variants = variants[variants["key"] != ""]

    synonym_keys = {skill_key(k): skill_key(v) for k, v in SKILL_SYNONYMS.items()}
    variants["group"] = variants["key"].replace(synonym_keys)
    excluded_keys = {skill_key(t) for t in EXCLUDED_TERMS}
    variants = variants[~variants["group"].isin(excluded_keys)]

    forms = (variants.groupby(["group", "form"], sort=False)["job_count"].sum()
             .reset_index().sort_values("job_count", ascending=False))
    totals = forms.groupby("group")["job_count"].transform("sum")
    forms["searched"] = (forms["job_count"] >= MIN_VARIANT_SHARE * totals) & forms["form"].str.isascii()

    # Name each group after its most frequent form, unless that form is a synonym source.
    canonical = {skill_key(v): v for v in SKILL_SYNONYMS.values()}
    vocab = (forms.groupby("group", sort=False)
             .agg(skill=("form", "first"), job_count=("job_count", "sum"), n_variants=("form", "size"))
             .join(forms[forms["searched"]].groupby("group")["form"].agg(list).rename("forms")))
    vocab["skill"] = [canonical.get(g, name) for g, name in zip(vocab.index, vocab["skill"])]
    vocab = vocab.sort_values("job_count", ascending=False)
    vocab["forced"] = False
    vocab = add_forced_skills(vocab.head(top_n), vocab)
    vocab["pattern"] = [SKILL_PATTERNS.get(row.skill) or skill_pattern(row.forms) for row in vocab.itertuples()]
    logger.info("Built skill vocabulary: top %d of %d distinct raw skills + %d forced (%d terms excluded)",
                min(top_n, len(vocab)), len(counts), int(vocab["forced"].sum()), len(EXCLUDED_TERMS))
    return vocab.reset_index(drop=True)


def add_forced_skills(top: pd.DataFrame, all_skills: pd.DataFrame) -> pd.DataFrame:
    """Append the FORCED_SKILLS missing from `top` and give every forced skill its canonical name and forms.

    `all_skills` is the full frequency-sorted vocabulary indexed by group key, so a forced
    skill keeps its linkedin_jobs job count and spelling variants when it has any. Forced
    skills never listed in linkedin_jobs get a job count of 0. Appended skills are sorted by
    job count after the top skills.
    """
    top = top.copy()
    extra = []
    for skill in FORCED_SKILLS:
        key = skill_key(skill)
        source = top if key in top.index else all_skills
        if key in source.index:
            row = source.loc[key].copy()
        else:
            row = pd.Series({"job_count": 0, "n_variants": 0, "forms": np.nan})
        forms = row["forms"] if isinstance(row["forms"], list) else []
        forms = list(dict.fromkeys([skill, *forms, *EXTRA_SKILL_FORMS.get(skill, [])]))
        if key in top.index:
            top.at[key, "skill"], top.at[key, "forms"], top.at[key, "forced"] = skill, forms, True
        else:
            row["skill"], row["forms"], row["forced"] = skill, forms, True
            extra.append(row.rename(key))
    extra = pd.DataFrame(extra).sort_values("job_count", ascending=False)
    extra = extra.astype({"job_count": int, "n_variants": int, "forced": bool})
    return pd.concat([top, extra])


def skill_pattern(forms: list) -> str:
    """Build a regex matching any of a skill's `forms` as a whole phrase in lowercase text.

    Words may be separated by whitespace, hyphens, or nothing, so "problem solving",
    "problem-solving", and "problemsolving" all match. Custom boundaries are used instead
    of \\b so skills ending in symbols (e.g. "c++") still match.
    """
    alternatives = []
    for form in forms:
        words = [re.escape(w) for w in re.split(r"[\s\-]+", form) if w]
        alternatives.append(r"[\s\-]*".join(words))
    return r"(?<![a-z0-9])(?:" + "|".join(alternatives) + r")(?![a-z0-9])"


def match_description_skills(df: pd.DataFrame, vocab: pd.DataFrame) -> pd.Series:
    """Return a `matched_skills` list per row: vocabulary skills found in description + skills_desc.

    Skills whose phrase contains another vocabulary skill (e.g. "project management"
    contains "management") are matched first, longest first, and their matches are blanked
    out of the text. The shorter skill then counts only where it appears on its own,
    which avoids tautological association rules like project management -> management.
    Skills are listed in vocabulary order (most common first).
    """
    text = (df["description"].fillna("") + " " + df["skills_desc"].fillna("")).str.lower()
    patterns = dict(zip(vocab["skill"], vocab["pattern"]))
    forms = dict(zip(vocab["skill"], vocab["forms"]))
    containers = [skill for skill in patterns
                  if any(other != skill and re.search(patterns[other], form)
                         for other in patterns for form in forms[skill])]

    def contains(skill: str, text: pd.Series) -> pd.Series:
        """Return whether `skill` occurs in each text once its SKILL_EXCLUSIONS phrases are blanked."""
        if skill in SKILL_EXCLUSIONS:
            text = text.str.replace(SKILL_EXCLUSIONS[skill], " ", regex=True)
        return text.str.contains(patterns[skill], regex=True)

    hits = {}
    for skill in sorted(containers, key=lambda s: max(len(f) for f in forms[s]), reverse=True):
        hits[skill] = contains(skill, text)
        text = text.str.replace(patterns[skill], " ", regex=True)
    for skill in patterns:
        if skill not in hits:
            hits[skill] = contains(skill, text)
    hits = pd.DataFrame(hits, index=df.index)[list(patterns)]
    matched = hits.apply(lambda row: row.index[row.to_numpy()].tolist(), axis=1)
    logger.info("Matched skills: %d nested phrases matched first (%s)", len(containers), ", ".join(containers))
    logger.info("Matched description skills: %d of %d jobs have at least one, mean %.1f per job",
                int((matched.str.len() > 0).sum()), len(matched), matched.str.len().mean())
    return matched


def build_cleaned_jobs(raw_dir: Path, stats: dict, vocab: pd.DataFrame) -> pd.DataFrame:
    """Run the full postings cleaning pipeline and return the final cleaned_jobs frame.

    `vocab` is the skill vocabulary from build_skill_vocabulary, used for `matched_skills`.
    """
    df = load_postings(raw_dir)
    stats["postings_rows"] = len(df)
    before = len(df)
    df = df.drop_duplicates("job_id")
    stats["dropped_duplicate_job_id"] = before - len(df)

    df, stats["salary_values_from_salaries_csv"] = attach_salaries(df, raw_dir)
    df = attach_skills(df, raw_dir)
    df = attach_industries(df, raw_dir)
    df = normalize_titles(df)
    df["experience_level"] = df["formatted_experience_level"].fillna("Unknown")

    df, stats["salary_values_annualized"] = annualize_salary(df)
    df = filter_salary_rows(df, stats)
    df = drop_duplicate_postings(df, stats)
    df, stats["salary_values_imputed"] = impute_salary_by_experience(df)

    df["salary_tier"], stats["tier_thresholds"] = assign_salary_tier(df["normalized_salary"])
    df["normalized_salary"] = df["normalized_salary"].round(2)
    df["matched_skills"] = match_description_skills(df, vocab)
    stats["final_rows"] = len(df)
    return df[OUTPUT_COLUMNS].reset_index(drop=True)


def load_linkedin_jobs_skills(raw_dir: Path) -> pd.DataFrame:
    """Load linkedin_jobs/job_skills.csv and split each comma-separated string into a cleaned list."""
    path = raw_dir / "linkedin_jobs" / "job_skills.csv"
    df = pd.read_csv(path)
    logger.info("Loaded %s: %d rows", path.name, len(df))
    df = df.dropna(subset=["job_skills"]).drop_duplicates("job_link")
    df["skills_list"] = df["job_skills"].str.split(",").apply(clean_skill_list)
    df = df[df["skills_list"].str.len() > 0]
    return df[["job_link", "skills_list"]].reset_index(drop=True)


def benchmark_ds_salaries(raw_dir: Path, thresholds: tuple, cleaned: pd.DataFrame) -> dict:
    """Compare LinkedIn salary tiers against the Data Science Salaries dataset (US, USD).

    Returns tier thresholds and per-experience-level medians from both sources.
    """
    ds = pd.read_csv(raw_dir / "ds_salaries" / "DataScience_salaries_2025.csv")
    us = ds[(ds["company_location"] == "US") & (ds["employment_type"] == "FT")]
    p33, p66 = us["salary_in_usd"].quantile(list(TIER_QUANTILES)).tolist()
    ds_tiers = pd.cut(us["salary_in_usd"], bins=[-np.inf, *thresholds, np.inf], labels=TIER_LABELS)
    ds_medians = (us.assign(experience_level=us["experience_level"].map(DS_EXPERIENCE_MAP))
                  .groupby("experience_level")["salary_in_usd"].median())
    li_medians = cleaned.groupby("experience_level")["normalized_salary"].median()
    return {
        "ds_rows_total": len(ds),
        "ds_rows_us_fulltime": len(us),
        "ds_thresholds": (p33, p66),
        "ds_share_in_linkedin_tiers": ds_tiers.value_counts(normalize=True).reindex(TIER_LABELS).round(3).to_dict(),
        "median_by_experience": pd.DataFrame({"linkedin_postings": li_medians,
                                              "ds_salaries_us": ds_medians}).round(0),
    }


def load_cleaned_jobs(path: Path) -> pd.DataFrame:
    """Read cleaned_jobs.csv back, parsing the list columns from their string form into Python lists."""
    df = pd.read_csv(path)
    for col in LIST_COLUMNS:
        df[col] = df[col].apply(ast.literal_eval)
    return df


def build_summary(cleaned: pd.DataFrame, jobs_skills: pd.DataFrame, vocab: pd.DataFrame,
                  stats: dict, benchmark: dict) -> str:
    """Build the plain-text Stage 2 preprocessing summary."""
    line = "=" * 80
    p33, p66 = stats["tier_thresholds"]
    ds33, ds66 = benchmark["ds_thresholds"]
    skill_counts = cleaned["skills_list"].explode().value_counts()
    jobs_skill_counts = jobs_skills["skills_list"].explode().value_counts()
    matched_counts = cleaned["matched_skills"].explode().value_counts()
    unmatched = [s for s in vocab["skill"] if s not in matched_counts.index]
    tier_by_skill = (cleaned[["matched_skills", "normalized_salary"]].explode("matched_skills")
                     .groupby("matched_skills")["normalized_salary"].agg(["count", "median"])
                     .query("count >= 200").sort_values("median", ascending=False))
    parts = [
        "SkillMap — Stage 2 Preprocessing Summary",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        f"{line}\nLinkedIn Job Postings 2023-2024 -> data/processed/cleaned_jobs.csv\n{line}",
        f"Raw postings rows:                        {stats['postings_rows']:>8,}",
        f"Dropped duplicate job_id:                 {stats['dropped_duplicate_job_id']:>8,}",
        f"Salary values filled from salaries.csv:   {stats['salary_values_from_salaries_csv']:>8,}",
        f"Salary values annualized from pay_period: {stats['salary_values_annualized']:>8,}",
        f"Dropped: no normalized_salary/min_salary: {stats['dropped_no_salary']:>8,}",
        f"Dropped: non-USD currency:                {stats['dropped_non_usd']:>8,}  {stats['non_usd_currencies']}",
        f"Dropped: salary outside [${MIN_PLAUSIBLE_SALARY:,}, ${MAX_PLAUSIBLE_SALARY:,}]: "
        f"{stats['dropped_implausible_salary']:>6,}",
        f"Dropped: duplicate postings (same company/title/description/salary): "
        f"{stats['dropped_duplicate_postings']:>4,}",
        f"Salaries imputed (experience median):     {stats['salary_values_imputed']:>8,}",
        f"Final rows:                               {stats['final_rows']:>8,}",
        "",
        "-- Salary tiers (33rd / 66th percentile of normalized_salary) --",
        f"Low  <= ${p33:,.0f}",
        f"Mid  <= ${p66:,.0f}",
        f"High >  ${p66:,.0f}",
        cleaned["salary_tier"].value_counts().reindex(TIER_LABELS).to_string(),
        "",
        "-- normalized_salary distribution --",
        cleaned["normalized_salary"].describe().round(0).to_string(),
        "",
        "-- Experience level --",
        cleaned["experience_level"].value_counts().to_string(),
        "",
        "-- Salary tier by experience level (row %) --",
        (pd.crosstab(cleaned["experience_level"], cleaned["salary_tier"], normalize="index")
         .reindex(columns=TIER_LABELS) * 100).round(1).to_string(),
        "",
        "-- Skills (job-function categories from mappings/skills.csv) --",
        f"Distinct skills: {len(skill_counts)}",
        f"Jobs with no skills: {int((cleaned['skills_list'].str.len() == 0).sum()):,}",
        f"Mean skills per job: {cleaned['skills_list'].str.len().mean():.2f}",
        skill_counts.head(15).to_string(),
        "",
        f"-- Matched skills ({len(vocab)} skills found in descriptions: top {TOP_N_SKILLS} linkedin_jobs "
        f"skills + {int(vocab['forced'].sum())} forced technical skills, "
        f"{int(vocab['forced'].iloc[TOP_N_SKILLS:].sum())} of them beyond the top {TOP_N_SKILLS}) --",
        f"Jobs with >= 1 matched skill: {int((cleaned['matched_skills'].str.len() > 0).sum()):,} "
        f"of {len(cleaned):,}",
        f"Mean matched skills per job: {cleaned['matched_skills'].str.len().mean():.1f}",
        f"Jobs with >= 1 forced technical skill: "
        f"{int(cleaned['matched_skills'].map(lambda s: bool(set(s) & set(FORCED_SKILLS))).sum()):,}",
        "Forced technical skills by job count:",
        matched_counts.reindex(FORCED_SKILLS).fillna(0).astype(int).sort_values(ascending=False).to_string(),
        f"Vocabulary skills never matched: {unmatched if unmatched else 'none'}",
        f"Excluded non-skill terms: {sorted(EXCLUDED_TERMS)}",
        f"Synonyms merged: {SKILL_SYNONYMS}",
        f"Context-restricted skills (Phase 6): driving, organization; phrases excluded per skill: "
        f"{ {k: v.count('|') + 1 for k, v in SKILL_EXCLUSIONS.items()} } (see SKILL_EXCLUSIONS)",
        "Spelling variants per skill are listed in data/processed/skill_vocabulary.csv",
        "Most frequent matched skills:",
        matched_counts.head(20).to_string(),
        "",
        "Highest median salary by matched skill (skills in >= 200 jobs):",
        tier_by_skill.head(10).round(0).to_string(),
        "",
        "Lowest median salary by matched skill (skills in >= 200 jobs):",
        tier_by_skill.tail(10).round(0).to_string(),
        "",
        "-- Top industries --",
        f"Jobs with Unknown industry: {int((cleaned['industry'] == 'Unknown').sum()):,}",
        cleaned["industry"].value_counts().head(10).to_string(),
        "",
        "-- Nulls in cleaned_jobs --",
        cleaned.isna().sum().to_string(),
        "",
        f"{line}\n1.3M LinkedIn Jobs & Skills -> data/processed/linkedin_jobs_skills.csv\n{line}",
        f"Jobs with skills: {len(jobs_skills):,}",
        f"Distinct skills:  {len(jobs_skill_counts):,}",
        f"Mean skills per job: {jobs_skills['skills_list'].str.len().mean():.1f}",
        "Top 20 skills:",
        jobs_skill_counts.head(20).to_string(),
        "",
        f"{line}\nBenchmark: Data Science Salaries 2020-2025 (US, full-time)\n{line}",
        f"Rows used: {benchmark['ds_rows_us_fulltime']:,} of {benchmark['ds_rows_total']:,}",
        f"ds_salaries 33rd / 66th percentile: ${ds33:,.0f} / ${ds66:,.0f}",
        f"Share of ds_salaries rows in LinkedIn tiers: {benchmark['ds_share_in_linkedin_tiers']}",
        "Median salary by experience level (ds EN/MI/SE/EX mapped to Entry/Associate/Mid-Senior/Director):",
        benchmark["median_by_experience"].to_string(),
        "",
    ]
    return "\n".join(parts)


def run_pipeline(project_root: Path = None) -> dict:
    """Run Stage 2 end to end, writing cleaned CSVs to data/processed/ and the summary to outputs/.

    Returns a dict with the cleaned frames, stats, benchmark results, and summary text.
    """
    root = project_root or find_project_root()
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    output_dir = root / "outputs"
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {}
    jobs_skills = load_linkedin_jobs_skills(raw_dir)
    vocab = build_skill_vocabulary(jobs_skills)
    cleaned = build_cleaned_jobs(raw_dir, stats, vocab)
    benchmark = benchmark_ds_salaries(raw_dir, stats["tier_thresholds"], cleaned)

    cleaned_path = processed_dir / "cleaned_jobs.csv"
    cleaned.to_csv(cleaned_path, index=False)
    logger.info("Saved %s (%d rows)", cleaned_path, len(cleaned))

    jobs_skills_path = processed_dir / "linkedin_jobs_skills.csv"
    jobs_skills.to_csv(jobs_skills_path, index=False)
    logger.info("Saved %s (%d rows)", jobs_skills_path, len(jobs_skills))

    vocab_path = processed_dir / "skill_vocabulary.csv"
    vocab.to_csv(vocab_path, index=False)
    logger.info("Saved %s (%d skills)", vocab_path, len(vocab))

    summary = build_summary(cleaned, jobs_skills, vocab, stats, benchmark)
    summary_path = output_dir / "02_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    logger.info("Saved %s", summary_path)

    return {"cleaned": cleaned, "jobs_skills": jobs_skills, "vocab": vocab, "stats": stats,
            "benchmark": benchmark, "summary": summary}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_pipeline()
