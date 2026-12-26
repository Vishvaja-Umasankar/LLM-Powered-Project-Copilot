"""Status report agent built with LangGraph and LangChain.

Run from the repo root:
    python -m agent.report_agent

The same report as src/report_generator.py, but the model's draft is checked and,
if it fails, sent back with the problems to be rewritten:

    prepare -> draft -> check -> finish
                 ^        |
                 +--------+   (problems found and attempts left)

The checks are plain code, so the model never marks its own work.
"""
import argparse
from pathlib import Path
from typing import TypedDict

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from src.model import predict_risk
from src.report_generator import (LLM_MODEL, OLLAMA_URL, SYSTEM_PROMPT, board_table,
                                  check_citations, facts, risk_flags)

ROOT = Path(__file__).resolve().parent.parent
MAX_ATTEMPTS = 3
MAX_WORDS = 350          # the limit SYSTEM_PROMPT asks for
HEADINGS = ["## Summary", "## Completed", "## In progress",
            "## Risks and blockers", "## Next steps"]


class ReportState(TypedDict, total=False):
    """Everything the steps share. Each step returns only the keys it changes."""
    board: pd.DataFrame
    standup: str
    week_of: str
    scored: pd.DataFrame
    status: pd.Series
    messages: list          # the conversation with the model
    draft: str
    attempts: int
    problems: list          # what the last check found
    report: str


def find_problems(draft: str, valid_keys) -> list:
    """Invented ticket keys, missing or misordered headings, and overlong drafts."""
    problems = []
    unknown = check_citations(draft, valid_keys)["unknown"]
    if unknown:
        problems.append(f"These ticket keys are not on the board: {', '.join(unknown)}.")
    lines = [line.strip() for line in draft.splitlines()]
    missing = [h for h in HEADINGS if h not in lines]
    if missing:
        problems.append(f"These headings are missing: {', '.join(missing)}.")
    elif [lines.index(h) for h in HEADINGS] != sorted(lines.index(h) for h in HEADINGS):
        problems.append("The five headings are in the wrong order.")
    words = len(draft.split())
    if words > MAX_WORDS:
        problems.append(f"The report is {words} words; keep it under {MAX_WORDS} and do "
                        "not list every ticket.")
    return problems


def build_agent(llm):
    """Wire the steps into a graph. `llm` is any LangChain chat model."""

    def prepare(state: ReportState) -> dict:
        board = state["board"]
        scored = predict_risk(board)
        status = (board["Status"] if "Status" in board.columns
                  else pd.Series("Unknown", index=board.index)).reindex(scored.index).astype(str)
        user = (
            f"Week of: {state.get('week_of') or 'not given'}\n\n"
            f"Facts (computed):\n{facts(scored, status)}\n\n"
            "Board (key | summary | type | status | assignee | due | model risk | risk reasons):\n"
            f"{board_table(board, scored)}\n\n"
            f"Stand-up notes:\n{state.get('standup', '').strip() or 'None provided.'}\n\n"
            "Draft the weekly status report now."
        )
        return {"scored": scored, "status": status, "attempts": 0,
                "messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(user)]}

    def draft(state: ReportState) -> dict:
        messages = list(state["messages"])
        if state.get("problems"):
            messages.append(HumanMessage(
                "Your draft failed these checks:\n- " + "\n- ".join(state["problems"])
                + "\nRewrite the whole report and fix them. Use only the data given."))
        reply = llm.invoke(messages).content
        return {"draft": reply, "attempts": state["attempts"] + 1,
                "messages": messages + [AIMessage(reply)]}

    def check(state: ReportState) -> dict:
        return {"problems": find_problems(state["draft"], state["scored"]["key"])}

    def next_step(state: ReportState) -> str:
        return "draft" if state["problems"] and state["attempts"] < MAX_ATTEMPTS else "finish"

    def finish(state: ReportState) -> dict:
        report = state["draft"].rstrip() + "\n\n" + risk_flags(state["scored"], state["status"])
        if state["problems"]:    # out of attempts: say so, never hide it
            report = ("> CHECK BEFORE SENDING: " + " ".join(state["problems"])
                      + "\n\n" + report)
        return {"report": report}

    graph = StateGraph(ReportState)
    for name, step in [("prepare", prepare), ("draft", draft),
                       ("check", check), ("finish", finish)]:
        graph.add_node(name, step)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "draft")
    graph.add_edge("draft", "check")
    graph.add_conditional_edges("check", next_step, ["draft", "finish"])
    graph.add_edge("finish", END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft a status report with the agent.")
    parser.add_argument("--board", default=ROOT / "data" / "raw" / "apache_demo_board.csv")
    parser.add_argument("--standup", help="Markdown file with stand-up notes")
    parser.add_argument("--week-of", default="")
    args = parser.parse_args()

    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL,
                     temperature=0.2, num_ctx=16384)
    standup = Path(args.standup).read_text() if args.standup else ""
    result = build_agent(llm).invoke({"board": pd.read_csv(args.board),
                                      "standup": standup, "week_of": args.week_of})
    print(result["report"])
    print(f"\n--- drafts: {result['attempts']} | "
          f"checks: {'passed' if not result['problems'] else 'FAILED'}")


if __name__ == "__main__":
    main()
