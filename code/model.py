#!/usr/bin/env python3
"""Role classifier: compare feature settings and classifiers with company-grouped CV.

    python model.py --data ../data/jobs_tech.csv.gz --out ../results
"""
import argparse, pathlib
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import f1_score, accuracy_score

def tfidf(vocab):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english", sublinear_tf=True, max_features=vocab)

def clf(name):
    return {"logreg": LogisticRegression(C=5, max_iter=2000, class_weight="balanced"),
            "linear_svm": LinearSVC(C=0.5, class_weight="balanced"),
            "naive_bayes": MultinomialNB(alpha=0.1),
            "random_forest": RandomForestClassifier(200, class_weight="balanced", n_jobs=-1, random_state=0)}[name]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/jobs_tech.csv.gz")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    X, y, g = df["description"].fillna(""), df["role"], df["company"]
    cv = GroupKFold(a.folds)
    rows = []
    def run(name, pipe):
        p = cross_val_predict(pipe, X, y, groups=g, cv=cv)
        rows.append(dict(model=name, macro_f1=f1_score(y, p, average="macro"), accuracy=accuracy_score(y, p)))
        print(rows[-1], flush=True)
    run("majority class", DummyClassifier(strategy="most_frequent"))
    for vocab in (300, 3000):
        for c in ("logreg", "linear_svm", "naive_bayes", "random_forest"):
            run(f"tfidf{vocab}+{c}", make_pipeline(tfidf(vocab), clf(c)))
    run("tfidf300+chi2(100)+logreg", make_pipeline(tfidf(300), SelectKBest(chi2, k=100), clf("logreg")))
    run("tfidf3000+svd(100)+logreg", make_pipeline(tfidf(3000), TruncatedSVD(100, random_state=0), clf("logreg")))
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(out / "model_comparison.csv", index=False)

if __name__ == "__main__":
    main()
