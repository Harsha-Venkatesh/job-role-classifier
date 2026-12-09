#!/usr/bin/env python3
"""Role advisor prototype: type your skills, get the three most suitable roles.

Trains logistic regression on skill flags found in each tech posting (plus years of experience).
Evaluated with cross-validation grouped by company. Rough prototype, not polished.

  python advisor.py --data ../data/jobs_tech.csv.gz --eval
  python advisor.py --data ../data/jobs_tech.csv.gz --skills "python, pytorch, llm, aws" --years 3
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

SKILLS = {
    "python": r"\bpython\b", "java": r"\bjava\b", "javascript": r"\bjavascript\b", "typescript": r"\btypescript\b",
    "rust": r"\brust\b", "c++": r"c\+\+", "scala": r"\bscala\b", "kotlin": r"\bkotlin\b", "swift": r"\bswift\b",
    "sql": r"\bsql\b", "react": r"\breact\b", "kubernetes": r"\bkubernetes\b|\bk8s\b", "docker": r"\bdocker\b",
    "terraform": r"\bterraform\b", "aws": r"\baws\b", "gcp": r"\bgcp\b|google cloud", "azure": r"\bazure\b",
    "linux": r"\blinux\b", "ci/cd": r"\bci/cd\b", "spark": r"\bspark\b", "kafka": r"\bkafka\b",
    "airflow": r"\bairflow\b", "postgres": r"\bpostgres(?:ql)?\b", "pytorch": r"\bpytorch\b",
    "tensorflow": r"\btensorflow\b", "llm": r"\bllms?\b|large language model", "nlp": r"\bnlp\b",
    "machine learning": r"machine learning", "deep learning": r"deep learning", "statistics": r"\bstatistic",
    "figma": r"\bfigma\b", "user research": r"user research", "prototyping": r"\bprototyp",
    "roadmap": r"\broadmap\b", "stakeholders": r"\bstakeholder", "a/b testing": r"a/b test|experimentation",
    "security": r"\bsecurity\b", "cryptography": r"\bcryptograph", "penetration testing": r"penetration test|\bpentest",
    "incident response": r"incident response", "distributed systems": r"distributed systems",
    "microservices": r"\bmicroservices?\b", "api": r"\bapis?\b", "ios": r"\bios\b", "android": r"\bandroid\b",
    "gpu": r"\bgpus?\b|\bcuda\b", "mlops": r"\bmlops\b", "agile": r"\bagile\b|\bscrum\b",
}
ALIASES = {"js": "javascript", "ts": "typescript", "k8s": "kubernetes", "cpp": "c++", "ml": "machine learning",
           "ai": "machine learning", "postgresql": "postgres", "cicd": "ci/cd", "llms": "llm", "ux": "user research"}
NAMES = list(SKILLS)


def matrix(texts):
    rx = {k: re.compile(v, re.I) for k, v in SKILLS.items()}
    return np.array([[int(bool(rx[k].search(t))) for k in NAMES] for t in texts], dtype=float)


def feats(X, years):
    return np.hstack([X, (np.clip(years, 0, 15) / 15.0)[:, None]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/jobs_tech.csv.gz")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--skills", default="")
    ap.add_argument("--years", type=float, default=2)
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    X = matrix(df["description"])
    F = feats(X, df["years_min"].to_numpy(dtype=float))
    y, g = df["role"].to_numpy(), df["company"].to_numpy()

    if a.eval:
        for name, mk in [("majority class", lambda: DummyClassifier(strategy="most_frequent")),
                         ("logistic regression", lambda: LogisticRegression(max_iter=2000, class_weight="balanced"))]:
            f1s, top3 = [], []
            for tr, te in GroupKFold(5).split(F, y, g):
                m = mk().fit(F[tr], y[tr])
                f1s.append(f1_score(y[te], m.predict(F[te]), average="macro"))
                if hasattr(m, "predict_proba"):
                    order = np.argsort(-m.predict_proba(F[te]), axis=1)[:, :3]
                    top3.append(np.mean([y[te][i] in m.classes_[order[i]] for i in range(len(te))]))
            print(f"{name:20} macro-F1 {np.mean(f1s):.3f}" + (f"   true role in top 3: {np.mean(top3):.3f}" if top3 else ""))

    if a.skills:
        model = LogisticRegression(max_iter=2000, C=0.3, class_weight="balanced").fit(F, y)
        v = np.zeros(len(NAMES))
        for tok in re.split(r"[,;/\n]+", a.skills.lower()):
            tok = ALIASES.get(tok.strip(), tok.strip())
            if tok in NAMES:
                v[NAMES.index(tok)] = 1
        p = model.predict_proba(feats(v[None, :], np.array([a.years])))[0]
        print("Recognised:", ", ".join(n for n, x in zip(NAMES, v) if x) or "none")
        for i in np.argsort(-p)[:3]:
            print(f"  {model.classes_[i]:10} {p[i] * 100:5.1f}%")


if __name__ == "__main__":
    main()
