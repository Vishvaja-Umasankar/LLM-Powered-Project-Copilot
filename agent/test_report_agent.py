"""Tests the retry loop with a scripted model, so no Ollama is needed.

Run from the repo root:   python -m agent.test_report_agent
"""
import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent.report_agent import HEADINGS, MAX_ATTEMPTS, ROOT, build_agent

board = pd.read_csv(ROOT / "data" / "raw" / "apache_demo_board.csv")
GOOD = "\n".join(f"{h}\n- Not in the data." for h in HEADINGS)
prefix = build_agent(FakeListChatModel(responses=[GOOD])).invoke(
    {"board": board})["scored"]["key"].iloc[0].split("-")[0]
BAD = GOOD + f"\n- Done [{prefix}-999999999]"


def run(*replies):
    return build_agent(FakeListChatModel(responses=list(replies))).invoke({"board": board})


good = run(GOOD)
assert good["attempts"] == 1 and not good["problems"]

fixed = run(BAD, GOOD)
assert fixed["attempts"] == 2 and not fixed["problems"]

stuck = run(*[BAD] * MAX_ATTEMPTS)
assert stuck["attempts"] == MAX_ATTEMPTS and stuck["problems"]
assert stuck["report"].startswith("> CHECK BEFORE SENDING")

long = run(GOOD + " word" * 400, GOOD)
assert long["attempts"] == 2 and not long["problems"]

print("All 4 agent tests passed.")
