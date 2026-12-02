# AI Project Copilot

**Predict which Jira tasks will slip, explain why, and draft the weekly status report.**

A machine-learning delay-risk classifier and a locally hosted LLM report writer, combined in a
Streamlit dashboard. Built for MAI 104 (AI Project Management, Seneca Polytechnic) and demoed
on my own Jira board.

`Python` · `scikit-learn` · `pandas` · `TF-IDF` · `Streamlit` · `Ollama (Llama 3.1 8B)` · `Jira REST API` · `Git`

---

## The problem

Project managers spend time every week on two things: spotting which tasks are in trouble, and
writing that up for stakeholders. Both can be partly automated, but only if the automation is
measurable and trustworthy. This project splits the job between two kinds of AI, each doing what
it is good at:

| Part | Technique | Job | Why this tool |
|---|---|---|---|
| **Delay-risk model** | Supervised classification (logistic regression) | Decides which tickets are likely to be delayed | Measurable (F1, PR-AUC), same answer for the same input, explainable per ticket |
| **Report writer** | LLM (NLP), local Llama 3.1 8B | Writes the status report and plain-language risk notes | Good at writing, bad at judging risk, so it never decides what is risky |

## How it works

```
Apache Jira (public REST API)            My Jira board (CSV export)
        │                                          │
  fetch + clean + label                            ▼
        │                                  predict_risk()  ──►  risk level + reasons
  time-based split                                 │
        │                                          ▼
  train + tune + evaluate  ──► saved model   LLM drafts report (board + risk flags + stand-up notes)
                                                   │
                                                   ▼
                              citation check ──► human edit ──► saved report
```

## Screenshots

**Risk tab:** every ticket scored, with the top 3 to watch and plain-language reasons.
![Risk tab](docs/screenshots/01-risk.png)

**Status report tab:** the LLM draft with checked ticket citations, ready for a human edit.
![Status report tab](docs/screenshots/02-status-report.png)

**Model tab:** how the model was trained, its metrics and its limits.
![Model tab](docs/screenshots/03-model.png)

## Data

- **Source:** Apache Software Foundation's public Jira (Kafka, Flink, Cassandra), pulled through
  the REST API by [src/fetch_jira.py](src/fetch_jira.py). Query, date and counts are recorded in
  `data/raw/apache_jira_2026-11-26_meta.json` for citation.
- **Size:** 10,579 resolved tickets, 10,472 after cleaning (6 Epics and 101 tickets resolved in
  under 15 minutes removed; every rule is logged).
- **Why not the Kaggle copy:** it mirrors the same tickets but is mostly comments and change
  history, which describe what happened *after* creation and would leak the answer.
- **Privacy:** no reporter or assignee names, no comment text, no description text (only its length).

## Method

**Label.** Open-source tickets have no due dates, so "delayed" means *slower than the 75th
percentile of training tickets of the same issue type* (for example Bug 43 days, New Feature 118).
Thresholds come from training data only. The label is per type because resolution time is heavily
skewed (median 14 days, maximum 1,398).

**Leakage control.** Only information known at ticket creation is used as a feature. Comments,
votes, links and history were never fetched. The data only holds each ticket's *final* priority, so
a ticket could have been raised because it was late. The model's priority weight is negative
(higher priority, faster), which suggests this effect is not dominant, but it can't be ruled out.

**Split.** Sorted by creation date: oldest 80% train (Jan 2023 to Jun 2025), newest 20% test
(Jun 2025 to May 2026). A random split would let the model learn from the future.

**Features.** Issue type, project, component, priority (1 to 4), title length, description length,
weekday created, number of components, and TF-IDF of the title, all in one scikit-learn pipeline.
Rare words (fewer than 10 titles) are dropped after an early version memorised class names from
batches of related tickets.

**Models compared.** Stratified random baseline, logistic regression, random forest, both with
`class_weight="balanced"` since only about 1 in 4 tickets is delayed. The decision threshold was tuned on a
validation slice, and the test set was used once at the end.

## Results

| Model (test set, 2,095 tickets) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random baseline | 0.659 | 0.29 | 0.31 | 0.30 |
| Logistic regression | 0.572 | 0.29 | 0.56 | 0.38 |
| Random forest | 0.597 | 0.32 | 0.61 | 0.42 |

(The baseline varies from run to run because the random seed was deliberately left unset.)

- **Accuracy misleads here.** The baseline has the *highest* accuracy and catches almost no real
  delays. F1, recall and PR-AUC are the metrics that matter.
- **The signal is modest, and the report says so.** PR-AUC is about 0.32 for logistic regression and 0.35 for the
  forest, against 0.236 for random guessing. Predicting delay from ticket metadata alone is hard.
- **Deployed model: logistic regression.** The forest scores slightly higher, but each risk flag has to
  come with reasons that match the score. With a tuned threshold of 0.33, logistic regression reaches
  recall 0.83 and F1 0.39.
- **Rank-based risk levels.** High is the top 10% of training scores and Medium the next 15%. On the
  test set, High-risk tickets were delayed 38% of the time, Medium 28% and Low 20%.
- **Fairness check by issue type.** Large types score F1 0.38 to 0.46. Technical Debt is unreliable
  (only 14 delayed tickets in test), and the dashboard flags it.
- **Rejected experiment.** Workload features (recent tickets per project, open backlog) added about +0.01 F1
  and shifted between train and test because of right-censoring, so they were left out.

## LLM status reports and how hallucination is handled

The report generator ([src/report_generator.py](src/report_generator.py)) runs Llama 3.1 8B locally through
Ollama. No account is needed, it costs nothing, and board data never leaves the laptop. Safeguards:

1. The model sees **only** the board export, the model's risk flags and the stand-up notes.
2. Fixed report headings, and every claim must cite a ticket key such as `[MAI-6]`.
3. **Automatic citation check:** any ticket key not on the board is flagged as invented.
4. Low temperature (0.2) and a context window sized so a long board isn't silently cut off.
5. A human edits the draft; both the draft and the edited version can be saved to `pm/generated_reports/`.

**Measured on my own board (one test, 29 Nov 2026):** AI draft in about 30 seconds plus about
5 minutes of editing, against an estimated 30 minutes from scratch, saves **about 25 minutes (about 83%)**.
The draft had 0 invented tickets. Human review still found 2 to 3 stale statements, copied from a stand-up's
"doing today" list. The citation check catches fake tickets but not wrong statements about real ones, so
review needs a checklist.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# local LLM (macOS)
brew install ollama && brew services start ollama && ollama pull llama3.1:8b

python src/make_demo_board.py      # builds a demo board of 30 unseen real tickets
python -m streamlit run app/dashboard.py
```

The dashboard has three tabs: **Risk** (scored board, top 3 to watch, reasons), **Status report**
(generate, edit, save) and **Model** (how it was trained and its limits). To re-fetch the training data:
`python src/fetch_jira.py`. The raw CSVs are gitignored.

Score any Jira Cloud export:

```python
import pandas as pd
from src.model import predict_risk

scored = predict_risk(pd.read_csv("your_board_export.csv"))
```

`predict_risk` skips Epics, accepts Jira Cloud names (Highest/Lowest, Story, Subtask), repeated
Component columns and missing fields, and returns `risk_score`, `risk_level` and `reasons`.

## Repository

| Path | Contents |
|---|---|
| [notebooks/01_explore.ipynb](notebooks/01_explore.ipynb) | Data exploration and cleaning |
| [notebooks/02_model.ipynb](notebooks/02_model.ipynb) | Split, label, features, training, evaluation, fairness |
| [src/](src) | Data fetch, `model.py` (inference), `report_generator.py` (LLM) |
| [app/dashboard.py](app/dashboard.py) | Streamlit dashboard |
| [models/](models) | Saved model, `model_info.json`, results |
| [docs/](docs) | Notes on data, methodology and results |

## Limitations

- Only *fixed* tickets are in the training data. Open, Won't Fix and very recent slow tickets are
  missing (right-censoring), so delay is probably under-represented.
- Trained on three large open-source projects. It may not generalise to a student or company team,
  and the predictions on my own 8-task board are a demo, not a validated result.
- Predictive power is modest (PR-AUC about 0.32 to 0.35). The risk level is meant to prompt a look at a
  ticket, not to replace the PM's judgment.
- The 25-minute time saving comes from one test and an estimated baseline.

## Ethics and AI-use disclosure

- Dataset cited: Apache Software Foundation. (2026). *Apache JIRA issue tracker* [Data set].
  Retrieved November 26, 2026, from https://issues.apache.org/jira
- Bias and transparency: per-type fairness check, plain-language reasons for every flag, human review of
  every generated report.

## My contribution

I designed and built the technical system end to end:

- **Data:** wrote the Jira API fetch script, chose the data source, cleaned 10,579 tickets and logged every rule.
- **Modelling:** defined the delay label, controlled leakage, split by time, engineered features, compared three
  models, tuned the threshold and ran the fairness and error analysis.
- **Inference:** packaged the model as `predict_risk()` for real Jira Cloud exports.
- **LLM integration:** set up a local Llama 3.1 model, designed the prompt and the citation check, and measured
  the time saved and the report accuracy.
- **Dashboard:** the Streamlit app that combines the risk table, status report and model notes.

## Author

Vishvaja Umasankar. MAI 104 (AI Project Management), Seneca Polytechnic.
