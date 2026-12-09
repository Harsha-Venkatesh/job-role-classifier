# Final presentation: slides and speaker notes

Job Role Classifier, ESE 590. Slide order matches `final_deck.pdf`. The source deck files are in `deck_source/`.

## Slide 1: Predicting a job’s role from its posting

**On the slide:** ESE 590 · FINAL PROJECT Predicting a job’s role from its posting We scraped public job postings, built our own labeled dataset, and trained a model that reads a description and names one of six tech roles. Harsha Venkatesh and Melchizede Kumar Pulivarthy · Stony Brook University

**Say:** Open with one sentence: we collected real job postings ourselves, and trained a model that tells you which tech role a posting is. Mention there is a live demo at the end. Partner and professor names: Prof. Vibha Mane.

## Slide 2: Job titles are messy, descriptions are rich

**On the slide:** THE PROBLEM Job titles are messy, descriptions are rich Same role, many titles “Member of Technical Staff”, “Backend Engineer” and “Software Developer II” can be the same job. The text carries the signal Tools, duties and requirements in the description show what the work really is. Our task Read a description and predict one of six roles: software, ml_data, product, devops, security, design. Creative component: we built the dataset ourselves from live postings.

**Say:** Explain why this is useful (search, routing resumes, market analysis). Stress that the creative part is the dataset: nobody handed it to us.

## Slide 3: Public APIs, one snapshot, 43 companies

**On the slide:** DATASET · COLLECTION Public APIs, one snapshot, 43 companies 8,859 raw postings from Greenhouse and Lever job boards 43 companies with usable postings 2026-11-16 date of the snapshot, saved as raw JSON Endpoints: boards-api.greenhouse.io (content=true) and api.lever.co/v0/postings. No login, no scraping of rendered pages. Code: code/collect.py · company list in code/companies.txt

**Say:** collect.py reads company slugs and calls the two public APIs. Needs open internet, so it was run locally in Terminal. Be honest: the proposal said 100+ companies, we ended with 43 that returned data.

## Slide 4: From 8,859 raw postings to 3,118 tech postings

**On the slide:** DATASET · CLEANING From 8,859 raw postings to 3,118 tech postings Step What it does Left Normalize Unescape and strip HTML, one schema for both sources 8,859 Deduplicate Same company, title and text, listed once per location 7,440 Remove non-tech Sales, recruiting, support, finance and similar 3,118 Software 1,549 · ml_data 596 · product 363 · devops 232 · security 216 · design 162 Code: code/build_dataset.py · data/jobs_tech.csv.gz

**Say:** Greenhouse content is HTML escaped, so it needs unescaping first. Duplicates are the same posting repeated for each office. The class counts at the bottom show the imbalance: software is about half the data.

## Slide 5: Role labels come from title rules, then an audit

**On the slide:** DATASET · LABELS Role labels come from title rules, then an audit Rules Keyword patterns on the job title, then the department. First match wins. Non-tech patterns are checked first. Audit 110 random labels reviewed. About 81% were right. Most errors were sales or support jobs matching a tech word. Fix Rules rewritten and the dataset rebuilt. The review was done by Claude as a proxy for a hand check. Labels are rules, not human annotation. This limits what the score can mean.

**Say:** Say clearly: the labels are rule based. The audit was done by Claude, not by us, so treat 81 percent as an estimate. Future work is a hand labeled test set.

## Slide 6: Two ideas we tested and dropped

**On the slide:** WHAT WE LEARNED Two ideas we tested and dropped Salary prediction Pay was driven by which company posted the job (R² about 0.55). Skills added little on top. Dropped. Seniority prediction A tree on years of experience and education alone matched our text models. No gain from text. Dropped. Role prediction The description text clearly beats the baseline. This became the project. Dropping tasks that did not work is a result, not a failure.

**Say:** Present this as a finding. We tested both, the evidence said no, so we focused on the task where text matters.

## Slide 7: TF-IDF features and a linear classifier

**On the slide:** MODEL TF-IDF features and a linear classifier Features Words and word pairs, English stop words removed, 3,000 terms, sublinear tf, TF-IDF weights. Classifiers compared Logistic regression, linear SVM, naive Bayes, random forest. Reducers compared None, chi-square selection, truncated SVD. Vocabulary of 300 versus 3,000. Final model: logistic regression with balanced class weights, trained on all 3,118 postings. Code: code/model.py · code/final_eval_export.py

**Say:** Keep it simple: text becomes weighted word counts, a linear model scores each role. We tried several options and picked by macro-F1. Logistic regression and SVM tie, we chose logistic regression because it gives probabilities for the demo.

## Slide 8: Tested on companies the model has never seen

**On the slide:** EVALUATION Tested on companies the model has never seen Grouped by company 5-fold cross-validation where each fold holds out whole companies. Postings from one company share boilerplate, and a random split would leak it. Macro-F1 Average of per-class F1. Software is half the data, so plain accuracy would hide weak classes. Baseline Always predicting software gives 0.50 accuracy but only 0.11 macro-F1.

**Say:** This is the most important methodological point. If someone asks why the score is not higher, the answer is that we test on unseen companies, which is the harder and more honest setting.

## Slide 9: Macro-F1 0.71 against a 0.11 baseline

**On the slide:** RESULTS Macro-F1 0.71 against a 0.11 baseline Model Macro-F1 Accuracy Majority class 0.11 0.50 TF-IDF 300 + logistic regression 0.65 0.66 TF-IDF 3000 + naive Bayes 0.55 0.69 TF-IDF 3000 + random forest 0.70 0.76 TF-IDF 3000 + linear SVM 0.71 0.74 TF-IDF 3000 + logistic regression (final) 0.71 0.72 Full table: results/model_comparison.csv · 5-fold grouped by company

**Say:** Bigger vocabulary helped most, from 0.65 to 0.71. SVM and logistic regression are a tie within noise. Random forest has the best accuracy but lower macro-F1 because it favors the big class.

## Slide 10: Design and product are easy, devops is hard

**On the slide:** ERROR ANALYSIS Design and product are easy, devops is hard Role F1 design 0.88 product 0.82 software 0.75 ml_data 0.73 security 0.73 devops 0.36 Biggest confusions Software predicted as devops: 224 postings. Software predicted as ml_data: 174. Devops predicted as software: 91. Backend postings often mention cloud, Kubernetes or data pipelines, so devops text overlaps with software. Some errors are the title rule being wrong, not the model. results/confusion_matrix.csv · results/errors.csv

**Say:** Devops has few examples (232) and heavy overlap with backend text. Also remind that labels are title rules, so some model errors are label errors.

## Slide 11: Pick your skills, get roles to apply for

**On the slide:** LIVE DEMO Pick your skills, get roles to apply for In the browser The advisor model and 2,458 real postings ship as small JSON files. Everything runs client side. Nothing is sent to a server. What it shows Best-fit roles with a fit %, job titles to search for, and real postings with the skills you would still need. Checked The text classifier’s JavaScript port matches Python to within 0.00005 on 25 test postings. harsha-venkatesh.github.io/job-role-classifier

**Say:** Follow the demo script in docs/PROJECT_NOTES.md. Click Try: ML person, then Find roles. Repeat for infra and designer. Point out the titles to search and the skills to add on each posting. Then pick your own skills live.

## Slide 12: What this result does and does not show

**On the slide:** LIMITS AND NEXT STEPS What this result does and does not show Limits 43 companies, not 100+. Rule-based labels, about 81% accurate before fixes. One snapshot. Software is half the data. Next steps Hand-label a few hundred postings as a clean test set. Add more companies. Try a small transformer. Improve the devops rules. Everything is open Code, dataset, results, notes and the demo are in one GitHub repository. Thank you. Questions?

**Say:** Likely questions are listed in docs/PRESENTATION_NOTES.md: why devops is low, why group by company, how trustworthy the labels are, why not deep learning.
