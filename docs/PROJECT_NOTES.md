# Project notes: how it is built

## Goal
Given the text of a job posting, predict its role: software, ml_data, product, devops, security or design.
The creative component is that we built the dataset ourselves from live public postings.
Scope history: salary prediction was dropped (company pay level explained most of the variance, skills added little). Seniority was dropped (it did not beat a baseline that only used years of experience). Non-tech postings (sales, recruiting, support and so on) were removed, so this is a six-way tech-role task.

## Pipeline
1. **Collect** (`code/collect.py`). Reads company slugs from `companies.txt` and calls
   `boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true` and `api.lever.co/v0/postings/{slug}?mode=json`.
   Saves raw JSON in a dated folder. Snapshot used: 2026-11-16. It needs normal internet access.
2. **Clean** (`code/build_dataset.py`). Greenhouse content is HTML-escaped, so unescape and strip tags. Normalize both sources to one schema. Drop descriptions under 30 words. Deduplicate on (company, lowercase title, hash of the first 600 characters), because one posting is often listed once per location (`n_locations` keeps the count).
   Numbers: 8,859 raw postings, 1,419 duplicates removed, 7,440 kept, 4,322 non-tech removed, **3,118 tech postings from 43 companies** (2,938 Greenhouse, 180 Lever).
3. **Label.** The role comes from keyword rules on the job title, then the department. First match wins. Non-tech patterns (sales, recruiting, marketing, support engineer and similar) are removed first.
   Rules were revised after a manual review of 110 random labels, where about 81% were right. The main errors were non-tech jobs matching a tech word. This review was done by Claude, not by us, so it is a proxy for a hand check.
4. **Features** also extracted: years of experience (min and max), education level 0 to 4, 23 skill flags. The final text model uses only the description text.
5. **Model** (`code/model.py`). TF-IDF with 1 to 2 grams, min_df 2, English stop words, sublinear tf. Compared reducers (none, chi2, SVD) and classifiers (logistic regression, linear SVM, naive Bayes, random forest) at vocab 300 and 3000.
   **Evaluation is 5-fold GroupKFold by company**, so the model is always tested on companies it never saw. This matters because postings from one company share boilerplate. Main metric is macro-F1 because classes are imbalanced (software is 50%).
6. **Final model** (`code/final_eval_export.py`). TF-IDF 3,000 terms plus logistic regression (C=5, balanced class weights). It is trained on all data and exported to `web/model.json` (vocabulary, idf, coefficients, intercepts).
7. **Web demo** (`web/`). The main tab is the skills advisor (`advisor.js`, `advisor.json`, `postings.json`, built by `code/export_advisor.py`): the user picks skills and years, the advisor model ranks roles, curated job titles are suggested, and real postings are ranked by IDF-weighted skill overlap with the missing skills shown. The second tab is the text classifier below. `model.js` re-implements the sklearn tokenizer, stop-word removal, bigrams, sublinear tf, idf, L2 norm and softmax in JavaScript. It matched Python to within 0.00005 on 25 test postings. GitHub Pages is static, so the model runs in the browser.
8. **Advisor** (`code/advisor.py`). Logistic regression on skill flags plus years of experience. Gives top-3 roles for a skills list. Macro-F1 0.475, true role in top 3 for 90% of postings (majority baseline 74%).

## Results (company-held-out CV)
| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class | 0.11 | 0.50 |
| TF-IDF 300 + logreg | 0.65 | 0.66 |
| TF-IDF 300 + linear SVM | 0.66 | 0.69 |
| TF-IDF 3000 + naive Bayes | 0.55 | 0.69 |
| TF-IDF 3000 + random forest | 0.70 | 0.76 |
| TF-IDF 3000 + linear SVM | 0.714 | 0.74 |
| **TF-IDF 3000 + logreg (final)** | **0.712** | **0.72** |
Logreg was chosen over SVM because it is a tie on score and gives probabilities for the demo.
Full table: `results/model_comparison.csv`.

Per class F1: design 0.88, product 0.82, software 0.75, ml_data 0.73, security 0.73, devops 0.36.

## Error analysis
Biggest confusions (`results/confusion_matrix.csv`, `results/errors.csv`):
- software predicted as devops (224) and as ml_data (174). Many backend postings mention cloud, Kubernetes or data pipelines.
- devops is the weak class (F1 0.36, precision 0.30). Devops text overlaps heavily with software, and many software postings contain infrastructure words.
- Labels are title rules, so some "errors" are the model reading the description correctly and the rule being wrong or too narrow.

## Limitations (say these honestly)
- 43 companies, not the 100+ in the proposal. The scraper cannot run from our cloud tool, so it was run locally.
- Labels are rule-based, not human-annotated. Estimated label accuracy is about 81% before the rule fixes.
- Class imbalance: software is about 50% of the data. devops, security and design are each under 8%.
- One snapshot (2026-11-16). No time trends.
- The demo is only as good as the descriptions it sees. Very short or non-job text gives arbitrary answers.

## Future work
Hand-label a few hundred postings for a clean test set. Add more companies. Try a small transformer encoder. Fix devops with better rules or more data.

## Demo script (2 minutes)
1. Open the live site. Click "Try: ML person", then "Try: infra" and "Try: designer". Show the best-fit role, the titles to search and the missing skills on each posting. Then open the "Check a job description" tab, paste a posting and classify it.
1b. (old script) Click "Example: software", then Classify. Point out the probability bars and the "words pushing toward this role" chips.
2. Click "Example: devops" and "Example: design" to show it changes.
3. Paste a real posting from a company site that is not in our data. Show the result.
4. Show a failure on purpose: paste a backend job that mentions Kubernetes heavily and explain the devops confusion.
