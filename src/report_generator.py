"""Draft a weekly status report from the Jira board with a local LLM (Ollama).

Used by the dashboard:  from src.report_generator import generate_status_report

The LLM only WRITES. The risk levels come from the delay-risk model (src/model.py).
Safeguards against hallucination: the LLM gets only board data, must cite ticket keys,
must follow a fixed format, and every cited key is checked against the board.

AI-assisted code (Claude), reviewed by the author.
"""
import os
import re

import pandas as pd
import requests

# ---- The one place that talks to the LLM (swap this to change provider) ----
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")


def call_llm(system: str, user: str) -> str:
    """Send one request to the local Ollama server and return the reply text."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0.2,    # low = more factual, less creative
                        "num_ctx": 16384},     # Ollama's default window is small and
                                               # would silently cut off a long board
        },
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


# ---- The prompt ----
SYSTEM_PROMPT = """You are a project assistant who drafts weekly status reports for a
software team. You write ONLY from the facts, board data and stand-up notes you are given.

Rules:
1. Every statement about a ticket must cite its key in square brackets, e.g. [MAI-7].
2. Never invent tickets, people, dates, numbers or progress. If something is not in the
   data, write "Not in the data."
3. Use the numbers and ticket lists in "Facts (computed)" exactly. Never count yourself.
4. "Completed" lists only the Done tickets. "In progress" lists only the In Progress
   tickets. To Do tickets belong under "Next steps".
5. "Risks and blockers": the blockers from the stand-up notes, plus one sentence on the
   model's risk flags (a full list of flagged tickets is added below your report).
   Risk flags are early warnings, not certainties.
6. Use exactly these five headings, in this order, in Markdown:
   ## Summary
   ## Completed
   ## In progress
   ## Risks and blockers
   ## Next steps
7. Summary: 2-3 sentences. Other sections: short bullet points. Under 350 words total."""


def facts(scored: pd.DataFrame, status: pd.Series) -> str:
    """Counts and ticket lists done in code, because LLMs miscount and misfile."""
    def keys(mask):
        return ", ".join(scored.loc[mask, "key"]) or "none"

    low = status.str.lower()
    by_risk = scored["risk_level"].astype(str).value_counts().to_dict()
    high_open = (scored["risk_level"].astype(str) == "High") & (low != "done")
    return "\n".join([
        f"Total tickets: {len(scored)}",
        "By model risk level: " + ", ".join(f"{k} {v}" for k, v in by_risk.items()),
        f"Done ({(low == 'done').sum()}): {keys(low == 'done')}",
        f"In Progress ({(low == 'in progress').sum()}): {keys(low == 'in progress')}",
        f"To Do ({(low == 'to do').sum()}): {keys(low == 'to do')}",
        f"High-risk open tickets ({high_open.sum()}): {keys(high_open)}",
    ])


def risk_flags(scored: pd.DataFrame, status: pd.Series) -> str:
    """The model's flags, written by code so that none can be left out or altered."""
    high = scored[(scored["risk_level"].astype(str) == "High")
                  & (status.str.lower() != "done")]
    lines = ["## Model risk flags (added automatically)"]
    if high.empty:
        lines.append("No open ticket is rated High by the delay-risk model.")
    for _, t in high.iterrows():
        lines.append(f"- [{t['key']}] {t['title']}: score {t['risk_score']:.2f}; "
                     f"{'; '.join(t['reasons'])}")
    return "\n".join(lines)


def board_table(board: pd.DataFrame, scored: pd.DataFrame) -> str:
    """One line per ticket with only the fields the report needs."""
    def col(name):
        return board[name] if name in board.columns else pd.Series("", index=board.index)

    rows = pd.DataFrame({
        "key": scored["key"],
        "summary": scored["title"],
        "type": scored["issue_type"],
        "status": col("Status").reindex(scored.index).fillna(""),
        "assignee": col("Assignee").reindex(scored.index).fillna("Unassigned"),
        "due": col("Due date").reindex(scored.index).fillna(""),
        "risk": scored["risk_level"].astype(str),
        "risk_reasons": scored["reasons"].map(lambda r: "; ".join(r)),
    })
    return "\n".join(" | ".join(str(v) for v in row) for row in rows.itertuples(index=False))


def check_citations(report: str, valid_keys) -> dict:
    """Which ticket keys does the report cite, and are any of them invented?
    Only keys from projects on the board count (so "CEP-45" in a title is ignored)."""
    valid = set(valid_keys)
    prefixes = "|".join(sorted({k.split("-")[0] for k in valid}))
    cited = set(re.findall(rf"\b(?:{prefixes})-\d+\b", report)) if prefixes else set()
    return {"cited": sorted(cited), "unknown": sorted(cited - valid),
            "not_mentioned": sorted(valid - cited)}


def generate_status_report(board: pd.DataFrame, scored: pd.DataFrame,
                           standup: str = "", week_of: str = "") -> dict:
    """Draft the report. Returns the text, the prompt sent, and the citation check."""
    status = (board["Status"] if "Status" in board.columns
              else pd.Series("Unknown", index=board.index)).reindex(scored.index).astype(str)
    user = (
        f"Week of: {week_of or 'not given'}\n\n"
        f"Facts (computed):\n{facts(scored, status)}\n\n"
        "Board (key | summary | type | status | assignee | due | model risk | risk reasons):\n"
        f"{board_table(board, scored)}\n\n"
        f"Stand-up notes:\n{standup.strip() or 'None provided.'}\n\n"
        "Draft the weekly status report now."
    )
    draft = call_llm(SYSTEM_PROMPT, user)
    report = draft.rstrip() + "\n\n" + risk_flags(scored, status)
    return {"report": report, "prompt": user,
            "citations": check_citations(draft, scored["key"])}
