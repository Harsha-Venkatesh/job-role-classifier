# Job Role Classifier (ESE 590 project)

Scrape public job postings (Greenhouse and Lever APIs), build our own labeled dataset, and predict the **job role** of a posting from its description text.
Six roles: software, ml_data, product, devops, security, design.

**Live demo:** https://harsha-venkatesh.github.io/job-role-classifier/ (served from the repo root, redirects to `web/`)

| Folder | What is in it |
|---|---|
| `code/` | `collect.py` (scraper), `build_dataset.py` (clean, dedupe, label, features), `model.py` (model comparison), `final_eval_export.py` (final scores and model export), `advisor.py` (skills to role) |
| `data/jobs_tech.csv.gz` | Final dataset, 3,118 tech postings from 43 companies |
| `results/` | Model comparison, per-class scores, confusion matrix, error list |
| `web/` | The GitHub Pages demo (`index.html`, `advisor.js`, `model.js`, plus `advisor.json`, `postings.json`, `model.json`) |
| `docs/` | `PROJECT_NOTES.md` (how it is built) and `PRESENTATION_NOTES.md` (talk track and Q&A) |

## Run it
```
pip install pandas scikit-learn beautifulsoup4 lxml requests
cd code
python collect.py                                   # needs internet, writes data/raw/<date>/
python build_dataset.py --raw ../data/raw/2026-11-16 --out ../data/jobs_tech.csv.gz
python model.py                                     # about 5 minutes
python final_eval_export.py                         # writes results/ and web/model.json
python export_advisor.py                            # writes web/advisor.json and web/postings.json
python advisor.py --skills "python, pytorch, llm" --years 3
```
The raw JSON snapshot is not in the repo. `data/jobs_tech.csv.gz` is the processed output.
To try the demo locally: `cd web && python -m http.server` and open localhost:8000.

Read `docs/PROJECT_NOTES.md` first. The final presentation is in `docs/presentation/` (`final_deck.pptx`, `final_deck.pdf`, `SLIDES_AND_NOTES.md` with speaker notes, `deck_source/`). The final presentation is in `docs/presentation/` (`final_deck.pptx`, `final_deck.pdf`, `SLIDES_AND_NOTES.md` with speaker notes, `deck_source/`).
