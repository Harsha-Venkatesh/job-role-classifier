# Presentation notes (for the presenter)

Slides with per-slide speaker notes: `docs/presentation/SLIDES_AND_NOTES.md`. PDF: `docs/presentation/final_deck.pdf`.

Final deck slides in order, with what to say. About 10 minutes plus demo.

1. **Title.** "We scraped real job postings, built our own dataset, and trained a model that reads a posting and tells you which tech role it is."
2. **Problem.** Postings are free text, and titles vary a lot. A model that reads the description can sort them by role. Creative component: we built the dataset ourselves.
3. **Data collection.** Greenhouse and Lever public APIs, 43 companies, snapshot 2026-11-16. 8,859 raw postings.
4. **Cleaning.** Strip HTML, drop empty, dedupe (one posting is listed once per location). 7,440 unique. Then remove non-tech jobs. Final 3,118.
5. **Labels.** Keyword rules on title and department. We audited 110 labels, found about 81% correct, fixed the rules. Be upfront that the audit was done by Claude as a proxy for a hand check.
6. **Scope changes.** Dropped salary (company pay level dominates) and seniority (no better than a years-of-experience baseline). Say it as a finding, not a failure.
7. **Model.** TF-IDF plus a linear classifier. We compared 4 classifiers and 3 feature reducers.
8. **Evaluation.** Test on companies the model has never seen (GroupKFold by company). Metric is macro-F1 because software is half the data.
9. **Results.** Majority baseline 0.11. Final logistic regression 0.71 macro-F1, 72% accuracy. SVM is the same within noise.
10. **Per class and errors.** Design and product are easy (0.88, 0.82). Devops is hard (0.36) because it overlaps with software. Show the confusion matrix.
11. **Demo.** Live site, see the demo script in PROJECT_NOTES.md. Pick skills, click Find roles, show the titles and missing skills. Runs in the browser.
12. **Limitations and future work.** 43 companies, rule labels, one snapshot. Next: hand labels, more companies, transformer.

## Likely questions
- **Why is devops so low?** Overlap with backend text, and few examples (232). Labels come from titles, which are noisy.
- **Why group by company?** Same-company postings share boilerplate, so a random split would leak and inflate scores.
- **Are the labels trustworthy?** About 81% before fixes by our audit. They are rules, not human labels. That caps what the score means.
- **Why not deep learning?** Small dataset. TF-IDF plus a linear model is strong here and runs in the browser.
- **Why logistic regression over SVM?** Same score, and it gives probabilities for the demo.
- **Why only 43 companies?** The scraper needs open internet. We ran it locally. More slugs in `companies.txt` scales it.
- **Is any personal data in the dataset?** No. Public job postings only.
- **How does the demo work without a server?** The trained weights are a 200 KB JSON file and the tokenizer is re-implemented in JavaScript. We checked it matches Python.
