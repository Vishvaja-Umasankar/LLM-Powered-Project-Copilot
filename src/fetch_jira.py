"""
Pull a one-time snapshot of public Apache Jira issues for the delay-risk model.

Run once from the project folder:
    python src/fetch_jira.py

Output:
    data/raw/apache_jira_<date>.csv        one row per issue
    data/raw/apache_jira_<date>_meta.json  what was asked for, and when (for citation)

Source: Apache Software Foundation public Jira, https://issues.apache.org/jira
(read-only REST API, no login needed).
"""

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# 1. Settings: what we ask for
# ---------------------------------------------------------------------------
API_URL = "https://issues.apache.org/jira/rest/api/2/search"

PROJECTS = ["KAFKA", "FLINK", "CASSANDRA"]

# Only tickets created in this window.
# The end date is ~6 months before the pull, so slow tickets have had time
# to be resolved (avoids "right-censoring": the newest data looking fast
# only because the slow tickets are still open).
CREATED_FROM = "2023-01-01"
CREATED_TO = "2026-06-01"  # exclusive

# Only fields known when a ticket is CREATED, plus resolutiondate
# (needed for the label only, never as a feature).
# Deliberately NOT fetched: comments, watchers, votes, links, status history
# (they grow after creation = data leakage), and reporter/assignee names
# (privacy).
FIELDS = [
    "issuetype", "priority", "components", "summary", "description",
    "created", "resolutiondate", "project",
]

PAGE_SIZE = 100       # tickets per request
PAUSE_SECONDS = 1.0   # be polite to Apache's server
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


# ---------------------------------------------------------------------------
# 2. One page of results, with a few retries if the network hiccups
# ---------------------------------------------------------------------------
def fetch_page(jql: str, start_at: int) -> dict:
    params = {
        "jql": jql,
        "startAt": start_at,
        "maxResults": PAGE_SIZE,
        "fields": ",".join(FIELDS),
    }
    for attempt in range(1, 4):
        try:
            resp = requests.get(API_URL, params=params, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as err:
            wait = 5 * attempt
            print(f"  request failed ({err}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Giving up after 3 attempts at startAt={start_at}")


# ---------------------------------------------------------------------------
# 3. Turn one raw issue (nested JSON) into one flat row
# ---------------------------------------------------------------------------
def to_row(issue: dict) -> dict:
    f = issue["fields"]
    description = f.get("description") or ""
    return {
        "key": issue["key"],
        "project": f["project"]["key"],
        "issue_type": (f.get("issuetype") or {}).get("name"),
        "priority": (f.get("priority") or {}).get("name"),
        "component": ";".join(c["name"] for c in f.get("components") or []),
        "title": f.get("summary") or "",
        "desc_len": len(description),  # keep the length, not the text
        "created": f.get("created"),
        "resolved": f.get("resolutiondate"),
    }


# ---------------------------------------------------------------------------
# 4. Page through every project and collect the rows
# ---------------------------------------------------------------------------
def fetch_project(project: str) -> list[dict]:
    jql = (
        f"project = {project} AND resolution = Fixed "
        f"AND created >= {CREATED_FROM} AND created < {CREATED_TO} "
        f"ORDER BY created ASC"
    )
    rows, start_at = [], 0
    while True:
        page = fetch_page(jql, start_at)
        issues = page.get("issues", [])
        rows.extend(to_row(i) for i in issues)
        total = page.get("total", 0)
        print(f"  {project}: {len(rows)} / {total}")
        start_at += len(issues)
        if not issues or start_at >= total:
            return rows
        time.sleep(PAUSE_SECONDS)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pulled_on = date.today().isoformat()

    all_rows = []
    for project in PROJECTS:
        print(f"Fetching {project} ...")
        all_rows.extend(fetch_project(project))

    df = pd.DataFrame(all_rows).drop_duplicates(subset="key")
    csv_path = OUT_DIR / f"apache_jira_{pulled_on}.csv"
    df.to_csv(csv_path, index=False)

    meta = {
        "source": "Apache Software Foundation public Jira, https://issues.apache.org/jira",
        "api": API_URL,
        "pulled_on": pulled_on,
        "projects": PROJECTS,
        "created_from": CREATED_FROM,
        "created_to_exclusive": CREATED_TO,
        "filter": "resolution = Fixed",
        "fields": FIELDS,
        "rows": len(df),
        "rows_per_project": df["project"].value_counts().to_dict(),
    }
    (OUT_DIR / f"apache_jira_{pulled_on}_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nSaved {len(df)} issues to {csv_path}")
    print(df["project"].value_counts().to_string())


if __name__ == "__main__":
    main()
