"""Delay-risk model: load the saved pipeline and score Jira tickets.

Used by the dashboard:  from src.model import predict_risk
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse

# ---- Load the saved model and its settings (paths work from any folder) ----
MODELS = Path(__file__).resolve().parent.parent / "models"
model = joblib.load(MODELS / "delay_model.joblib")
info = json.loads((MODELS / "model_info.json").read_text())

CAT = info["features"]["CAT"]
MEDIUM = info["risk_bands"]["medium"]   # top 25% of training scores
HIGH = info["risk_bands"]["high"]       # top 10% of training scores
names = model.named_steps["pre"].get_feature_names_out()
coefs = model.named_steps["clf"].coef_[0]

# ---- Map Jira names onto the ones the model was trained with ----
PRIORITY_MAP = {
    "Blocker": 4, "Urgent": 4, "Highest": 4,
    "Critical": 3, "High": 3,
    "Major": 2, "Normal": 2, "Medium": 2,
    "Minor": 1, "Trivial": 1, "Not a Priority": 1, "Low": 1, "Lowest": 1,
}
TYPE_MAP = {"Story": "New Feature", "Subtask": "Sub-task", "Spike": "Task"}


def column(board, name, default):
    """A column from the export, or a column of defaults if the export lacks it."""
    if name in board.columns:
        return board[name].fillna(default)
    return pd.Series(default, index=board.index)


def prepare(board: pd.DataFrame) -> pd.DataFrame:
    """Turn a Jira CSV export into the columns the model expects."""
    df = pd.DataFrame(index=board.index)
    df["key"] = column(board, "Issue key", "")
    df["title"] = column(board, "Summary", "").astype(str)
    df["issue_type"] = column(board, "Issue Type", "Task").replace(TYPE_MAP)
    df["project"] = column(board, "Project name", "Unknown")
    df["priority"] = column(board, "Priority", "Medium").map(PRIORITY_MAP).fillna(2)
    if "Description length" in board.columns:          # demo board: length only
        df["desc_len"] = board["Description length"].fillna(0)
    else:
        df["desc_len"] = column(board, "Description", "").astype(str).str.len()
    df["title_len"] = df["title"].str.len()

    # Jira repeats the column for each component: Component/s, Component/s.1, ...
    comp_cols = [c for c in board.columns if c.startswith("Component")]
    comps = board[comp_cols].apply(
        lambda row: [str(v).strip() for v in row if pd.notna(v) and str(v).strip()], axis=1
    ) if comp_cols else pd.Series([[]] * len(board), index=board.index)
    df["main_component"] = comps.map(lambda c: c[0] if c else "none")
    df["n_components"] = comps.map(len)

    created = pd.to_datetime(column(board, "Created", None), format="mixed",
                             dayfirst=True, errors="coerce")
    df["created_dow"] = created.dt.day_of_week.fillna(0).astype(int)
    return df


def readable(name, value):
    """Turn a column name like 'cat__project_KAFKA' into 'project is KAFKA'."""
    group, feat = name.split("__", 1)
    if group == "num":
        return f"{'high' if value > 0 else 'low'} {feat}"
    if group == "txt":
        return f'title mentions "{feat}"'
    for col in CAT:
        if feat.startswith(col + "_"):
            val = feat[len(col) + 1:]
            if val == "infrequent_sklearn":
                val = "a rarely seen value"
            return f"{col} is {val}"
    return feat


def reasons(df, k=3):
    """Top k features pushing each ticket towards 'delayed'."""
    X = model.named_steps["pre"].transform(df)
    X = X.toarray() if sparse.issparse(X) else X
    out = []
    for x in X:
        push = x * coefs
        idx = push.argsort()[::-1][:k]
        out.append([readable(names[j], x[j]) for j in idx if push[j] > 0])
    return out


def predict_risk(board: pd.DataFrame) -> pd.DataFrame:
    """Score every ticket: risk_score, risk_level (Low/Medium/High), reasons."""
    if "Issue Type" in board.columns:                  # epics group work; the model was
        board = board[board["Issue Type"] != "Epic"]   # never trained on them
    df = prepare(board)
    df["risk_score"] = model.predict_proba(df)[:, 1]
    df["risk_level"] = pd.cut(df["risk_score"], [0, MEDIUM, HIGH, 1.0],
                              labels=["Low", "Medium", "High"],
                              include_lowest=True, right=False)
    df["reasons"] = reasons(df)
    return df.sort_values("risk_score", ascending=False)