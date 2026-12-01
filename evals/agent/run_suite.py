"""Run every task in tasks.jsonl and write a summary.

  PYTHONPATH=. .venv/bin/python evals/agent/run_suite.py
  PYTHONPATH=. .venv/bin/python evals/agent/run_suite.py --ids Q1,Q3
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from evals.agent.grade import grade_task
from evals.agent.runner import load_config, load_tasks, run_agent_trace


async def _run_all(task_ids: set[str] | None) -> list[dict]:
    rows = []
    for task in load_tasks():
        if task.get("id", "").startswith("TODO_"):
            continue
        if task_ids and task["id"] not in task_ids:
            continue
        if task.get("writes_db"):
            print(f"SKIP {task['id']} (writes_db=true — use a throwaway user first)")
            continue
        print(f"Running {task['id']}...", flush=True)
        trace = await run_agent_trace(
            task["user_id"], task["message"], grounded=bool(task.get("grounded", True))
        )
        grades = grade_task(trace, task)
        rows.append({"task": task, "trace": trace, "grades": grades})
        print(f"  passed={grades['passed']} tools={trace['tools_used']}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="", help="Comma-separated task ids")
    args = ap.parse_args()
    task_ids = {x.strip() for x in args.ids.split(",") if x.strip()} or None

    rows = asyncio.run(_run_all(task_ids))
    passed = sum(1 for r in rows if r["grades"]["passed"])
    summary = {
        "n_tasks": len(rows),
        "n_passed": passed,
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "at": datetime.now(timezone.utc).isoformat(),
    }

    cfg = load_config()
    out_dir = Path(cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"suite_{stamp}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "latest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()