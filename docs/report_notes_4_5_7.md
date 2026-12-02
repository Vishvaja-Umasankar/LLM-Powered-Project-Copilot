# Report notes: sections 4, 5 and 7

Author: Vishvaja Umasankar. For the final report (sections 4 Data,
5 AI methodology, 7 Results and evaluation). All numbers come from
notebooks/01_explore.ipynb, notebooks/02_model.ipynb, and models/.

_Drafted with AI assistance (Claude) from the project's notebooks, code and notes;
checked by Vishvaja. List in the AI-use disclosure._

---

## 4. Data: sources, cleaning, labels, privacy (about 2.5 pages)

### 4.1 Source
- **Apache Software Foundation public Jira** (issues.apache.org), REST API
  (`/rest/api/2/search`), no login. Pulled once on 26 Nov 2026 with `src/fetch_jira.py`;
  the query, date and row counts are saved in `data/raw/apache_jira_2026-11-26_meta.json`.
- **Why not the Kaggle file named in the proposal:** it is a copy of the same Apache tickets,
  several gigabytes, mostly comments and change history. Those fields describe what happened
  *after* a ticket was created, so they would leak the answer (see 4.4). Using the original
  source is smaller, cleaner and citable. Logged as a scope change.
- **Projects:** KAFKA, FLINK, CASSANDRA (active, well-maintained, different priority schemes).
- **Filter:** `resolution = Fixed`, created 1 Jan 2023 – 31 May 2026. Pulled in late
  November 2026, so every ticket had at least 6 months to be resolved (limits
  right-censoring, see 4.5).
- **Fields kept:** key, project, issue type, priority, components, title, description
  *length*, created, resolved.
- **Raw size:** 10,579 tickets (FLINK 4,799; KAFKA 3,808; CASSANDRA 1,972).
- Citation (APA): Apache Software Foundation. (2026). *Apache JIRA issue tracker*
  [Data set]. Retrieved November 26, 2026, from https://issues.apache.org/jira

### 4.2 Cleaning (every rule logged with rows removed)

| Rule | Why | Rows removed | Rows left |
|---|---|---|---|
| Drop unparseable dates or negative resolution time | Wrong dates give wrong labels | 0 | 10,579 |
| Drop Epics | Containers for many tasks; close only when all children close (median 309 days) | 6 | 10,573 |
| Drop tickets resolved in under 15 minutes | Logged after the work was done; their time is not real work time | 101 | **10,472** |

Transformations (no rows removed):
- **Priority** mapped to one 1–4 scale. CASSANDRA uses Urgent/High/Normal/Low; FLINK and KAFKA
  use the Jira default Blocker/Critical/Major/Minor/Trivial. Mapping: Blocker/Urgent = 4,
  Critical/High = 3, Major/Normal = 2, Minor/Trivial/Not a Priority/Low = 1.
- **Components**: blanks (about 27%) filled with "none"; tickets can list several
  components (12%).
- **Issue types** with fewer than 100 tickets merged into the closest type: one "Wish"
  ticket into "New Feature".
- Verified on reload: no missing values, no duplicate keys, fastest ticket 15.6 minutes.
- **Clean dataset:** 10,472 tickets (FLINK 4,740; KAFKA 3,788; CASSANDRA 1,944).
  Types: Bug 3,669; Sub-task 2,885; Improvement 2,468; Task 514; New Feature 382;
  Technical Debt 308; Test 246.

### 4.3 Label: what "delayed" means
- Open-source tickets have no due dates, so "late" cannot mean "missed the deadline".
  We define **delayed = took longer than 75% of training tickets of the same issue type**.
- Resolution time is very skewed (median 14.1 days, mean 70.6, maximum 1,398), so a
  percentile is used, not the mean; and it is **per issue type** because types differ
  a lot (a slow Bug is 43 days; a slow New Feature is 118).
- Thresholds come from the **training data only** (see 5.1), so the test set stays unseen:

| Issue type | Delayed if longer than (days) |
|---|---|
| Technical Debt | 27.9 |
| Bug | 43.2 |
| Sub-task | 62.7 |
| Test | 62.9 |
| Improvement | 82.9 |
| Task | 91.6 |
| New Feature | 118.3 |

- Share delayed: 25.0% in training, 23.6% in test (see 4.5 for why test is lower).

### 4.4 Leakage control
Only information known when a ticket is created is used. Not fetched: comments, watchers,
votes, links, change history, resolution fields. One known gap: we only have each ticket's
**final** priority; a ticket may have been raised to Blocker *because* it was late. The
model's priority weight is negative (higher priority = faster), which suggests this effect
is not dominant, but it cannot be ruled out.

### 4.5 Privacy, ethics and limitations of the data
- **Privacy:** no reporter or assignee names, no description text (only its length).
  For my own board, the CSV export (which contains names) stays in `data/raw/`, which is
  excluded from Git, and the LLM runs locally, so board data never leaves the laptop.
- **Right-censoring:** only tickets *fixed* by the pull date are included. Slow tickets
  created shortly before the cut-off are missing, so the newest data under-represents
  slow work (visible as 23.6% delayed in test vs 25.0% in training).
- Only fixed tickets: tickets closed as "Won't Fix" or still open are not represented.
- Three open-source projects: may not generalise to a student project or a company team.
- Terms of use: *to do: add Apache's terms for Jira content.*

---

## 5. AI methodology: model and LLM design (about 3 pages)

### 5.1 Overall design: two AI parts, each doing what it is good at
- A **machine-learning classifier predicts** which tickets are likely to be delayed. It can
  be measured (F1, PR-AUC) and gives the same answer for the same ticket.
- A **large language model writes** the weekly status report from the board, the model's
  risk flags and the stand-up notes. It does not decide what is risky.

### 5.2 Delay-risk model
- **Split by time:** tickets sorted by creation date; oldest 80% for training (8,377,
  Jan 2023 – Jun 2025), newest 20% for testing (2,095, Jun 2025 – May 2026). A random
  split would let the model learn from the future.
- **Features (all known at creation):**
  - categorical: issue type, project, main component (first listed);
  - numeric: priority (1–4), title length, description length, weekday created, number
    of components;
  - text: title words (TF-IDF, max 2,000 words, English stop words removed, a word must
    appear in at least 10 training titles).
- **Pipeline:** one-hot encoding (components seen fewer than 20 times grouped as "rare"),
  scaling of numeric features, TF-IDF; the whole pipeline is saved, so the same
  conversions apply to new boards.
- **Models compared:** a stratified random baseline; logistic regression; random forest
  (300 trees, min 5 tickets per leaf). Both real models use `class_weight="balanced"`
  because only about 1 in 4 tickets is delayed.
- **Threshold tuning:** the training data was split again (newest 20% as validation) to
  choose the probability cut-off with the best F1; the test set was used once at the end.
- **Rare-word fix:** an early version learned class names such as `remoteindexcachetest`
  from batches of related tickets (memorising). Requiring each word in at least 10 titles
  removed them and slightly improved the forest.
- **Explanations:** logistic regression gives each feature a weight; for each ticket, the
  top 3 features pushing it towards "delayed" (value × weight) are shown as reasons in
  plain phrases (e.g. *title mentions "migrate"*, *high description length*).
- **Model chosen for the dashboard: logistic regression**, even though the forest scores
  slightly higher, so that each ticket's score and its reasons come from the same model.
- **Risk levels in the dashboard are rank-based:** High = top 10% of training scores
  (≥ 0.70), Medium = top 10–25% (0.59–0.70), Low = the rest. The F1-optimal threshold
  (0.33) would flag 76% of tickets, which is useless on a dashboard.
- Saved as `models/delay_model.joblib` + `models/model_info.json`; `src/model.py`
  (`predict_risk`) scores a Jira CSV export, mapping Jira Cloud names (Highest/Medium/Lowest,
  Story, Subtask) onto the training scale.

### 5.3 LLM status-report generator
- **Model:** Llama 3.1 8B, run locally with Ollama. Chosen because it is free, needs no
  account, and keeps project data on the laptop (privacy); it also works offline for
  the demo. Trade-off: weaker instruction-following than large hosted models.
- **Settings:** temperature 0.2 (factual), context window 16,384 tokens (Ollama's default
  is small enough to silently cut off a board).
- **Prompt rules:** use only the given data; cite every ticket as [KEY]; never invent
  tickets, people, dates or numbers; fixed headings (Summary, Completed, In progress,
  Risks and blockers, Next steps); under 350 words.
- **Hybrid design (key finding from testing):** the LLM miscounted tickets (said 25 tickets
  and 14 High-risk instead of 30 and 10), filed To Do tickets under "In progress", and
  listed only 3 of 10 flagged tickets. Everything that must be exact is therefore computed
  in code and given to the LLM as facts (counts, which tickets are Done/In Progress/To Do),
  and the list of High-risk tickets with their reasons is appended by code. The LLM
  writes only the narrative and the stand-up blockers.
- **Citation check:** every ticket key the LLM cites is compared with the board; invented
  keys are shown in red. It cannot detect a wrong statement about a real ticket, so a
  human review remains necessary.
- Code: `src/report_generator.py`; dashboard: `app/dashboard.py`.

---

## 7. Results and evaluation (about 3 pages)

### 7.1 Model results on the test set (2,095 newest tickets, never seen in training)

Default decision threshold (0.5):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random baseline | 0.63–0.66 | 0.24–0.29 | 0.26–0.31 | **0.25–0.30** |
| Logistic regression | 0.572 | 0.289 | 0.561 | **0.382** |
| Random forest | 0.60 | 0.32 | 0.59–0.61 | **0.415** |

After threshold tuning on validation:

| Model | Threshold | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.33 | 0.255 | 0.826 | 0.389 | 0.321 |
| Random forest | ~0.47 | ~0.30 | ~0.69 | ~0.42 | ~0.35 |

(Random guessing PR-AUC = 0.236, the share of delayed tickets.)

Notes for the text:
- The random seeds were deliberately not fixed, so baseline and forest numbers vary slightly
  between runs (ranges above); logistic regression is deterministic.
- **Accuracy is misleading here:** the random baseline has the *highest* accuracy, because
  most tickets are on time. F1 and PR-AUC are used instead.
- Both models clearly beat the baseline (forest F1 0.42 vs about 0.27; recall more than
  doubled), so the features carry real signal. An F1 well below 0.9 is also evidence of no
  leakage: most causes of delay (who does the work, workload, deadlines) are not in the data.
- **Risk levels on the test set:** High tickets (12% of tickets) were late 38% of the time,
  Medium (16%) 28%, Low (72%) 20%, against 24% overall. The levels are ordered correctly,
  but even "High" is right only about 4 times in 10: the flags are early warnings.

### 7.2 What the model learned (explainability)
- Words pushing towards **delayed:** migrate, deprecated, transactions, Accord, CEP
  (Cassandra Enhancement Proposal), OOM, timestamp: large, structural work.
- Words pushing towards **on time:** testing, verify, release (Flink release-testing
  tickets are finished before each release by design).
- **Priority weight is negative (−0.17):** urgent tickets are fixed faster.
- Longer descriptions and more components push towards delayed; description length is
  the forest's most important feature.

### 7.3 Fairness check (random forest, F1 by issue type)
| Issue type | Delayed in test | F1 | Note |
|---|---|---|---|
| Improvement | 152 | 0.46 | |
| Task | 15 | 0.44 | few cases |
| Bug | 189 | 0.41 | |
| New Feature | 21 | 0.39 | few cases |
| Sub-task | 98 | 0.39 | |
| Test | 5 | 0.33 | too few to judge |
| **Technical Debt** | 14 | **0.07–0.21** | **weak: do not rely on flags for this type** |

Performance is consistent for the large types (0.39–0.46). Technical Debt is a real
weakness (shortest threshold, few training tickets); the dashboard says so.
*Optional: add the same table by project (cell not yet added in the notebook).*

### 7.4 Rejected experiment
A workload feature (tickets opened in the same project in the previous 30 days; open backlog)
added only about 0.01 F1, and its values shifted between training and test (mean 113 vs 70)
because of right-censoring. Rejected; reported as a tried-and-failed idea.

### 7.5 Status-report quality and time saved
- **Time saved (one trial, indicative only):** AI draft about 30 seconds + 5 minutes of
  editing, against an estimated 30 minutes to write the report by hand: about 25 minutes
  (about 83%) saved. The 30 minutes is an estimate, not a measured time.
- **Draft quality (first real report, 29 Nov):** 305 words; citation check passed (0
  invented tickets). The edit added 2 missing items (progress on MAI-9/MAI-10; MAI-12 has
  no owner). 2–3 outdated statements copied from the stand-up's "doing today" list were
  not caught in the 5-minute edit: human review needs a checklist.
- **Errors found during testing** (before the hybrid design): wrong ticket counts, tickets
  in the wrong section, flagged tickets left out, a wrong status claim ("began working on
  the delay-risk model", which was finished). After moving counts and lists into code, the
  counting and filing errors no longer appeared in testing.
- *To do (guide's method): take 3 generated reports, split them into statements, mark
  each correct / wrong / not supported, and report accuracy = correct ÷ all. So far only
  reports from one day exist; note this limitation if no more are generated.*

### 7.6 Demo boards
- **My own Jira board (MAI, 8 stories):** all tickets rated Low (top score 0.57). Expected:
  the model learned from Apache tickets, and my tickets look nothing like them. The
  dashboard therefore also shows "Top 3 to watch" (ranked within the board).
- **Apache demo board:** 30 unseen test tickets, 10 drawn at random per risk level
  (`src/make_demo_board.py`, not hand-picked). On this small sample, High and Low were
  each late 3 of 10 times: 10 per level is too few to show the pattern, which is clear on
  all 2,095 test tickets (38% vs 20%). Used to show how the tool works, not as evidence.

### 7.7 Limitations (for section 7 or 8)
- Modest predictive power (F1 about 0.4): flags are prompts to look, not predictions to
  act on.
- Trained on three Apache projects; scores on my board are a demonstration, not validated.
- Final priority only (possible leakage); right-censoring in recent data.
- Weak on Technical Debt; too few Test/Task delays to evaluate.
- LLM: can make wrong statements about real tickets that the citation check cannot catch;
  a small local model follows long rule lists only partly; every report needs human review.
- Time-saved figure is one trial with an estimated baseline.
