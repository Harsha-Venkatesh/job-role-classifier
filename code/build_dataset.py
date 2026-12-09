#!/usr/bin/env python3
"""Turn raw Greenhouse and Lever JSON into one labeled table.

Steps: normalize both formats, strip HTML, deduplicate, label the job role from the
title and department, drop non-tech postings, and extract simple numeric features
(years of experience, education level, skill flags).

Example:
    python build_dataset.py --raw ../data/raw/2026-11-16 --out ../data/jobs_tech.csv.gz
"""
import argparse
import datetime
import hashlib
import html
import json
import pathlib
import re

import pandas as pd
from bs4 import BeautifulSoup

# ---------------------------------------------------------------- text helpers


def html_to_text(raw):
    """Greenhouse sends HTML as escaped text, so unescape first and then strip tags."""
    if not raw:
        return ""
    soup = BeautifulSoup(html.unescape(raw), "lxml")
    return re.sub(r"\s+", " ", soup.get_text(" ")).strip()


# ---------------------------------------------------------------- normalizers


def from_greenhouse(slug, job):
    depts = " | ".join(d.get("name", "") for d in job.get("departments", []) if d.get("name"))
    return dict(
        posting_id=f"gh_{slug}_{job.get('id')}", source="greenhouse", company=slug,
        title=job.get("title", "").strip(), department=depts,
        location=(job.get("location") or {}).get("name", ""),
        posted=str(job.get("updated_at", ""))[:10], url=job.get("absolute_url", ""),
        description=html_to_text(job.get("content", "")),
    )


def from_lever(slug, job):
    cats = job.get("categories") or {}
    parts = [job.get("descriptionPlain") or html_to_text(job.get("description", ""))]
    for block in job.get("lists", []) or []:
        parts.append(block.get("text", ""))
        parts.append(html_to_text(block.get("content", "")))
    parts.append(job.get("additionalPlain") or html_to_text(job.get("additional", "")))
    created = job.get("createdAt")
    posted = datetime.datetime.fromtimestamp(created / 1000).date().isoformat() if created else ""
    return dict(
        posting_id=f"lv_{slug}_{job.get('id')}", source="lever", company=slug,
        title=(job.get("text") or "").strip(), department=cats.get("department") or cats.get("team") or "",
        location=cats.get("location") or "", posted=posted, url=job.get("hostedUrl", ""),
        description=re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip(),
    )


def load_raw(raw_dir):
    rows = []
    raw_dir = pathlib.Path(raw_dir)
    for path in sorted((raw_dir / "greenhouse").glob("*.json")):
        for job in json.loads(path.read_text()).get("jobs", []):
            rows.append(from_greenhouse(path.stem, job))
    for path in sorted((raw_dir / "lever").glob("*.json")):
        for job in json.loads(path.read_text()):
            rows.append(from_lever(path.stem, job))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- role labels
#
# The role is a keyword rule on the title, then on the department. Version 2 of the rules came
# out of a manual review of 110 random labels (about 81% were correct). The main errors were
# sales, recruiting, marketing and support jobs that matched a tech word, and "Software Engineer"
# titles that were pulled into product or design by a word elsewhere in the title.

TECH_ROLES = ["software", "ml_data", "product", "devops", "security", "design"]

# Jobs that sound technical but are sales, support, people, finance or hardware work.
NON_TECH = re.compile(
    r"\b(?:account (?:executive|manager|director)|sales|business partner|recruit\w*|talent|"
    r"people (?:partner|business|operations)|strateg\w*|marketing|writer|support (?:manager|specialist)|deals?|"
    r"coordinator|vice president|vp|counsel|legal|finance|accountant|payroll|real estate|workplace|facilities|"
    r"advocate|technical services|customer (?:success|support|engineer)|solutions? (?:engineer|architect)|"
    r"support engineer|electrical|mechanical|manufacturing|gtm|go-to-market|program manager|partnerships?|"
    r"enablement|community|executive assistant|chief of staff|procurement|compliance)\b", re.I)

SECURITY = re.compile(r"\b(?:security|appsec|infosec|trust and safety)\b|\bcryptograph", re.I)
PRODUCT_MGR = re.compile(r"\bproduct (?:manager|management|owner|lead)\b|\bproduct manager\b", re.I)
SOFT_STRICT = re.compile(
    r"\b(?:software|backend|back-end|frontend|front-end|full[- ]?stack|ios|android|mobile|web)\b[^,(]{0,25}\b(?:engineer|developer|engineering)\b", re.I)
ML_WORD = re.compile(r"\b(?:machine learning|ml|ai|nlp)\b|\bdata scien|\bresearch", re.I)
DEVOPS_WORD = re.compile(r"\b(?:devops|sre|site reliability|infrastructure|platform reliability|cloud|systems engineer)", re.I)

ROLE_RULES = [
    ("security", SECURITY),
    ("design", re.compile(r"\bdesigner\b|\bproduct design\b|\b(?:ux|ui)\b|user research|\bdesign (?:lead|manager|engineer)\b|\bdesign\b", re.I)),
    ("ml_data", re.compile(r"\b(?:machine learning|ml|ai|nlp)\b|\b(?:data scien|data engineer|data analy|analytics|research|computer vision)", re.I)),
    ("devops", DEVOPS_WORD),
    ("product", re.compile(r"\bproduct\b", re.I)),
    ("software", re.compile(r"\b(?:software|backend|back-end|frontend|front-end|full[- ]?stack|mobile|ios|android|engineer|developer|engineering)\b", re.I)),
]


def role_label(title, dept):
    title, dept = title or "", dept or ""
    if NON_TECH.search(title):
        return "other"
    if SECURITY.search(title):
        return "security"
    if PRODUCT_MGR.search(title):
        return "product"
    if SOFT_STRICT.search(title) and not ML_WORD.search(title) and not DEVOPS_WORD.search(title):
        return "software"
    for text in (title, dept):
        for name, rule in ROLE_RULES:
            if rule.search(text):
                return name
    return "other"


# ---------------------------------------------------------------- features

YEARS = re.compile(r"(\d{1,2})(?:\s*(?:-|–|to)\s*(\d{1,2}))?\s*\+?\s*(?:years|yrs)\b", re.I)
SKILLS = {
    "python": r"\bpython\b", "java": r"\bjava\b", "javascript": r"\bjavascript\b", "typescript": r"\btypescript\b",
    "go": r"\bgolang\b|\bGo\b", "rust": r"\brust\b", "cpp": r"c\+\+", "kubernetes": r"\bkubernetes\b|\bk8s\b",
    "docker": r"\bdocker\b", "aws": r"\baws\b", "gcp": r"\bgcp\b|google cloud", "azure": r"\bazure\b",
    "terraform": r"\bterraform\b", "sql": r"\bsql\b", "spark": r"\bspark\b", "pytorch": r"\bpytorch\b",
    "tensorflow": r"\btensorflow\b", "react": r"\breact\b", "kafka": r"\bkafka\b", "postgres": r"\bpostgres(ql)?\b",
    "linux": r"\blinux\b", "llm": r"\bllms?\b|large language model", "figma": r"\bfigma\b",
}


def years_range(text):
    lows, highs = [], []
    for lo, hi in YEARS.findall(text):
        lo = int(lo)
        hi = int(hi) if hi else lo
        if lo <= 25 and hi <= 25:
            lows.append(lo)
            highs.append(hi)
    return (min(lows), max(highs)) if lows else (0, 0)


def education_level(text):
    t = text.lower()
    if re.search(r"\b(ph\.?d|doctorate|doctoral)\b", t):
        return 4
    if re.search(r"\bmaster'?s\b|\bm\.?s\.? degree", t):
        return 3
    if re.search(r"\bbachelor'?s?\b|\bb\.?s\.? degree|undergraduate degree", t):
        return 2
    if re.search(r"currently (pursuing|enrolled)|pursuing a (bachelor|master|degree)|\bstudent\b", t):
        return 1
    return 0


# ---------------------------------------------------------------- main


def build(raw_dir):
    df = load_raw(raw_dir)
    if df.empty:
        raise SystemExit(f"No postings found under {raw_dir}")
    n_raw = len(df)
    df = df[df["description"].str.split().str.len().fillna(0) >= 30].copy()  # drop empty postings
    n_short = n_raw - len(df)

    # Deduplicate: the same posting is often repeated once per location.
    key = (df["company"] + "|" + df["title"].str.lower() + "|" +
           df["description"].str[:600].map(lambda s: hashlib.md5(s.encode()).hexdigest()))
    df["_key"] = key
    df["n_locations"] = df.groupby("_key")["posting_id"].transform("count")
    df = df.drop_duplicates("_key").drop(columns="_key")
    n_dedup = len(df)

    df["role"] = [role_label(t, d) for t, d in zip(df["title"], df["department"])]

    yr = df["description"].map(years_range)
    df["years_min"] = [a for a, _ in yr]
    df["years_max"] = [b for _, b in yr]
    df["education"] = df["description"].map(education_level)
    for name, pattern in SKILLS.items():
        rx = re.compile(pattern) if name == "go" else re.compile(pattern, re.I)
        df[f"skill_{name}"] = df["description"].map(lambda s, rx=rx: int(bool(rx.search(s))))

    print(f"raw postings {n_raw}, dropped {n_short} short ones, "
          f"{n_raw - n_short - n_dedup} duplicates removed, {n_dedup} kept")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="dated folder created by collect.py")
    ap.add_argument("--out", default="../data/jobs_tech.csv.gz", help="tech postings only (role != other)")
    ap.add_argument("--all-out", default="", help="optional: also write every posting, including role 'other'")
    args = ap.parse_args()

    df = build(args.raw)
    if args.all_out:
        df.to_csv(args.all_out, index=False)
    tech = df[df["role"] != "other"].reset_index(drop=True)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tech.to_csv(out, index=False)
    print(f"\nnon-tech postings removed: {len(df) - len(tech)}")
    print(f"tech postings kept: {len(tech)} from {tech['company'].nunique()} companies, sources {tech['source'].value_counts().to_dict()}")
    print("role counts:", tech["role"].value_counts().to_dict())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
