"""AI Project Copilot: Streamlit dashboard.

Run from the repo root:   python -m streamlit run app/dashboard.py

Page 1 Risk:          the delay-risk model scores every ticket on the Jira export.
Page 2 Status report: a local LLM drafts the weekly status report from the board.
Page 3 Model:         how the model was evaluated, and its limits.

AI-assisted code (Claude), reviewed by the author.
"""
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                     # so "src" can be imported

from src.model import predict_risk                # noqa: E402
from src.report_generator import LLM_MODEL, generate_status_report  # noqa: E402

st.set_page_config(page_title="AI Project Copilot", layout="wide")
st.title("AI Project Copilot")
st.caption("Delay-risk flags and AI-drafted status reports for a Jira board. "
           "AI outputs are drafts for a human to check.")

# ---------------- Sidebar: inputs ----------------
st.sidebar.header("Inputs")
BOARDS = {
    "Apache demo board (30 unseen real tickets)": ROOT / "data" / "raw" / "apache_demo_board.csv",
    "Upload a Jira CSV export": None,
}
choice = st.sidebar.radio("Board", list(BOARDS))
path = BOARDS[choice]
if path is None:
    upload = st.sidebar.file_uploader("Jira CSV export", type="csv")
    if upload is None:
        st.info("Upload the Jira CSV export in the sidebar to start.")
        st.stop()
    board = pd.read_csv(upload)
elif path.exists():
    board = pd.read_csv(path)
else:
    st.info(f"{path.relative_to(ROOT)} not found. Export the board from Jira, or run "
            "src/make_demo_board.py for the Apache demo board.")
    st.stop()
is_demo = "Actually late" in board.columns

notes = sorted((ROOT / "pm" / "standups").glob("*.md"))
standup = st.sidebar.text_area(
    "Stand-up notes (used in the report)",
    "" if is_demo or not notes else notes[-1].read_text(), height=200,
    key=f"standup_{choice}",
    help="Pre-filled from the latest file in pm/standups/ (empty for the demo board).")


@st.cache_data
def score(df: pd.DataFrame) -> pd.DataFrame:
    return predict_risk(df)


scored = score(board)
if "Status" in board.columns:
    scored["status"] = board["Status"].reindex(scored.index)

risk_tab, report_tab, model_tab = st.tabs(["Risk", "Status report", "Model"])

# ---------------- Page 1: Risk ----------------
with risk_tab:
    counts = scored["risk_level"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tickets", len(scored))
    c2.metric("High risk", int(counts.get("High", 0)))
    c3.metric("Medium risk", int(counts.get("Medium", 0)))
    c4.metric("Low risk", int(counts.get("Low", 0)))

    open_ = scored
    if "status" in scored.columns:
        open_ = scored[scored["status"].astype(str).str.lower() != "done"]
    if len(open_):
        st.subheader("Top 3 to watch on this board")
        st.caption("The highest risk scores among open tickets, compared with each "
                   "other (useful even when every ticket is Low overall).")
        for _, t in open_.head(3).iterrows():
            st.markdown(f"**{t['key']}** {t['title']} - score {t['risk_score']:.2f} "
                        f"({t['risk_level']}): {'; '.join(t['reasons'])}")

    show_done = st.checkbox("Include Done tickets", value=False)
    reveal = is_demo and st.checkbox("Reveal what actually happened (demo board only)")
    view = scored.copy()
    if not show_done and "status" in view.columns:
        view = view[view["status"].astype(str).str.lower() != "done"]

    view = view.assign(reasons=view["reasons"].map(lambda r: "; ".join(r)))
    cols = [c for c in ["key", "title", "issue_type", "status", "risk_level",
                        "risk_score", "reasons"] if c in view.columns]
    if reveal:
        view["actual"] = board["Actually late"].reindex(view.index)
        view["days taken"] = board["Actual days to resolve"].reindex(view.index)
        cols += ["actual", "days taken"]
        st.markdown("**How often each level was really late**")
        board_rates = (view.assign(late=view["actual"].eq("late"))
                           .groupby("risk_level", observed=True)["late"]
                           .agg(["sum", "count"]))
        compare = pd.DataFrame({
            "this board (30 tickets)": [f"{int(r['sum'])} of {int(r['count'])}"
                                        for _, r in board_rates.iterrows()],
        }, index=board_rates.index)
        compare["full test set (2,095 tickets)"] = compare.index.map(
            {"High": "38%", "Medium": "28%", "Low": "20%"})
        st.dataframe(compare, width="content")
        st.caption("10 tickets per level are too few to show the pattern: one or two "
                   "tickets change the picture. The full test set is the evidence; "
                   "this board shows how the tool works. Tickets were drawn at random "
                   "within each level, not hand-picked.")
    st.dataframe(
        view[cols], hide_index=True, width="stretch",
        column_config={
            "risk_score": st.column_config.ProgressColumn(
                "risk score", min_value=0.0, max_value=1.0, format="%.2f"),
            "reasons": st.column_config.TextColumn("why flagged", width="large"),
        })
    st.caption("High = riskier than 90% of the tickets the model learned from; "
               "Medium = riskier than 75%. Flags are early warnings: on test data, "
               "High tickets were late 38% of the time vs 24% overall. "
               "The model is weak on Technical Debt tickets.")

# ---------------- Page 2: Status report ----------------
with report_tab:
    st.write(f"Drafted by a local LLM (**{LLM_MODEL}** via Ollama): "
             "board data never leaves this computer.")
    week_of = st.date_input("Week of", value=date.today())

    if st.button("Generate status report", type="primary"):
        with st.spinner("Drafting... (a local model can take a minute)"):
            try:
                st.session_state["result"] = generate_status_report(
                    board, scored, standup, str(week_of))
            except Exception as err:   # Ollama not running, model missing, ...
                st.error(f"Could not reach the LLM: {err}. "
                         "Is Ollama running? Try: brew services start ollama")

    result = st.session_state.get("result")
    if result:
        cites = result["citations"]
        if cites["unknown"]:
            st.error("The draft cites tickets that are NOT on the board "
                     f"(possible hallucination): {', '.join(cites['unknown'])}")
        else:
            st.success(f"Citation check passed: all {len(cites['cited'])} "
                       "cited tickets exist on the board.")

        edited = st.text_area("Edit the draft before sending", result["report"],
                              height=420)
        with st.expander("Preview"):
            st.markdown(edited)

        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        st.download_button("Download (.md)", edited,
                           file_name=f"status_report_{stamp}.md")
        if st.button("Save to pm/generated_reports/"):
            out = ROOT / "pm" / "generated_reports"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{stamp}_draft.md").write_text(result["report"])
            (out / f"{stamp}_edited.md").write_text(edited)
            st.success(f"Saved draft and edited version to {out.relative_to(ROOT)}/")

        with st.expander("What the LLM was given (prompt)"):
            st.code(result["prompt"])

# ---------------- Page 3: Model ----------------
with model_tab:
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    st.subheader("How the delay-risk model was tested")
    st.write(f"**Model:** {info['model']}. **Trained on:** {info['trained_on']}.")
    st.write("A ticket counts as *delayed* if it took longer than 75% of training "
             "tickets of the same type:")
    st.dataframe(pd.Series(info["delay_limit_days"], name="days").to_frame(),
                 width="content")
    st.write("**Results on the newest 20% of tickets (never seen in training):**")
    st.dataframe(pd.read_csv(ROOT / "models" / "results.csv"), hide_index=True)
    st.caption("F1 balances catching delayed tickets against false alarms. "
               "The baseline guesses at random, so the gap to it is what the model adds.")
    st.subheader("Limitations")
    st.markdown(
        "- Trained on Apache open-source projects; my board is a different project, "
        "so its scores are a demonstration, not a validated result.\n"
        "- Uses only information known when a ticket is created; most of what makes "
        "work slow (people, workload, deadlines) is not in the data.\n"
        "- Only the final priority is known, so priority may partly reflect lateness.\n"
        "- Weak on Technical Debt tickets; too few Test/Task delays to evaluate.")
