"""Build a demo board of real Apache tickets the model never saw in training.

Run once from the repo root:   .venv/bin/python src/make_demo_board.py
Writes data/raw/apache_demo_board.csv in the same shape as a Jira CSV export.

Tickets come from the TEST set (newest 20%, created after the training period).
Ten are drawn at random from each risk level (High / Medium / Low), so the demo shows
the model's typical behaviour, not hand-picked successes. The real outcome is included
so the demo can reveal whether each ticket actually ran late.

AI-assisted code (Claude), reviewed by the author.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.model import predict_risk  # noqa: E402
PER_LEVEL = 10
SEED = 42

df = pd.read_parquet(ROOT / "data" / "processed" / "jira_clean.parquet")
df = df.sort_values("created").reset_index(drop=True)
test = df.iloc[int(len(df) * 0.8):].copy()          # same split as 02_model.ipynb

limits = json.loads((ROOT / "models" / "model_info.json").read_text())["delay_limit_days"]
test["late"] = test["days_to_resolve"] > test["issue_type"].map(limits)

# Shape it like a Jira export (multiple components -> repeated columns)
comps = test["component"].str.split(";").map(lambda c: [] if c == ["none"] else c)
board = pd.DataFrame({
    "Summary": test["title"],
    "Issue key": test["key"],
    "Issue Type": test["issue_type"],
    "Status": "To Do",                               # replayed as on the day it was created
    "Project name": test["project"],
    "Priority": test["priority_raw"],
    "Created": test["created"].dt.strftime("%d/%b/%y %I:%M %p"),
    "Description length": test["desc_len"],
    "Component/s": comps.str[0],
    "Component/s.1": comps.str[1],
    "Actual days to resolve": test["days_to_resolve"].round(0).astype(int),
    "Actually late": test["late"].map({True: "late", False: "on time"}),
})

scored = predict_risk(board)
board["level"] = scored["risk_level"].reindex(board.index).astype(str)
demo = pd.concat(
    board[board["level"] == lvl].sample(PER_LEVEL, random_state=SEED)
    for lvl in ["High", "Medium", "Low"]
).drop(columns="level")

out = ROOT / "data" / "raw" / "apache_demo_board.csv"
demo.to_csv(out, index=False)
print(f"Wrote {len(demo)} tickets to {out.relative_to(ROOT)}")
