#!/usr/bin/env python3
"""Final model: per-class scores, confusion matrix, error analysis, then train on all data and export JSON for the web demo."""
import json, pathlib, argparse
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/jobs_tech.csv.gz")
ap.add_argument("--out", default="../results")
ap.add_argument("--web", default="../web")
a = ap.parse_args()
out, web = pathlib.Path(a.out), pathlib.Path(a.web)
out.mkdir(exist_ok=True); web.mkdir(exist_ok=True)

df = pd.read_csv(a.data)
X, y, g = df["description"].fillna(""), df["role"], df["company"]
mk_vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english", sublinear_tf=True, max_features=3000)
mk_clf = lambda: LogisticRegression(C=5, max_iter=2000, class_weight="balanced")
from sklearn.pipeline import make_pipeline
p = cross_val_predict(make_pipeline(mk_vec(), mk_clf()), X, y, groups=g, cv=GroupKFold(5))
labels = ["software", "ml_data", "product", "devops", "security", "design"]
rep = classification_report(y, p, labels=labels, output_dict=True)
pd.DataFrame(rep).T.round(3).to_csv(out / "per_class.csv")
cm = pd.DataFrame(confusion_matrix(y, p, labels=labels), index=labels, columns=labels)
cm.to_csv(out / "confusion_matrix.csv")
err = df.assign(predicted=p)[p != y][["company", "title", "department", "role", "predicted"]]
err.to_csv(out / "errors.csv", index=False)
print("macro-F1", round(f1_score(y, p, average="macro"), 3), "acc", round(accuracy_score(y, p), 3))
print(pd.DataFrame(rep).T.round(2)); print(cm)
print(err.groupby(["role", "predicted"]).size().sort_values(ascending=False).head(8))

vec, clf = mk_vec(), mk_clf()
Xf = vec.fit_transform(X); clf.fit(Xf, y)
vocab = vec.get_feature_names_out()
model = {"classes": list(clf.classes_), "vocab": list(vocab), "idf": [round(float(v), 5) for v in vec.idf_],
         "coef": [[round(float(v), 4) for v in row] for row in clf.coef_], "intercept": [round(float(v), 4) for v in clf.intercept_],
         "stop_words": sorted(vec.get_stop_words()), "ngram": [1, 2]}
(web / "model.json").write_text(json.dumps(model, separators=(",", ":")))
print("model.json KB", (web / "model.json").stat().st_size // 1024)
# reference predictions for JS parity test
samples = df.sample(25, random_state=1)
ref = [{"text": t, "proba": [round(float(v), 5) for v in pr]} for t, pr in zip(samples["description"], clf.predict_proba(vec.transform(samples["description"])))]
(out / "parity_ref.json").write_text(json.dumps(ref))
