#!/usr/bin/env python3
"""Train the skills-to-role advisor on all data and export JSON for the web demo (web/advisor.json, web/postings.json)."""
import json, re, collections, argparse, pathlib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from advisor import SKILLS, ALIASES, NAMES, matrix, feats

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/jobs_tech.csv.gz")
ap.add_argument("--web", default="../web")
a = ap.parse_args()
web = pathlib.Path(a.web)
df = pd.read_csv(a.data)
X = matrix(df["description"])
F = feats(X, df["years_min"].to_numpy(dtype=float))
clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000).fit(X, df["role"])  # skills only, no years

LEVEL = re.compile(r"\b(senior|sr\.?|staff|principal|lead|junior|jr\.?|associate|intern|manager|head of|i{1,3}|iv|v|\d)\b|[,(\-].*$", re.I)
def norm(t):
    t = re.sub(r"\s+", " ", LEVEL.sub(" ", t)).strip(" ,-/")
    return t.title() if len(t) > 3 else ""
titles = {}
for role, g in df.groupby("role"):
    c = collections.Counter(t for t in g["title"].map(norm) if t)
    titles[role] = [t for t, _ in c.most_common(7)]

adv = {"skills": NAMES, "aliases": ALIASES, "classes": list(clf.classes_),
       "coef": [[round(float(v), 3) for v in r] for r in clf.coef_], "intercept": [round(float(v), 3) for v in clf.intercept_],
       "titles": titles, "idf": [round(float(np.log(len(df) / (1 + X[:, i].sum()))), 3) for i in range(len(NAMES))]}
(web / "advisor.json").write_text(json.dumps(adv, separators=(",", ":")))

BAD = re.compile(r'people|recruit|director|sales|account|marketing|finance|legal|partner|strateg|analyst ii|operations|planning|economist', re.I)
keep = (X.sum(1) >= 3) & ~df['title'].str.contains(BAD).to_numpy()
posts = [{"t": r.title, "c": r.company, "r": r.role, "u": r.url, "y": int(r.years_min), "s": [i for i in np.nonzero(x)[0].tolist()]}
         for r, x in zip(df[keep].itertuples(), X[keep])]
(web / "postings.json").write_text(json.dumps(posts, separators=(",", ":")))
print({k: v[:4] for k, v in titles.items()})
print(len(posts), "postings,", (web / "postings.json").stat().st_size // 1024, "KB")
