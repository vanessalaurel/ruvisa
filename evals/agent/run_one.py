"""Run a single eval task: trace + grade.

  PYTHONPATH=. .venv/bin/python evals/agent/run_one.py --id Q1
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from evals.agent.grade import grade_task
from evals.agent.runner import EVALS_DIR, load_config, load_task, run_agent_trace


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="Task id from tasks.jsonl")
    ap.add_argument("--no-grade", action="store_true", help="Only run agent, skip grade.py")
    args = ap.parse_args()

    task = load_task(args.id)
    grounded = bool(task.get("grounded", True))
    print(f"Task {task['id']}: {task['message']!r} (grounded={grounded})")

    trace = asyncio.run(
        run_agent_trace(task["user_id"], task["message"], grounded=grounded)
    )
    print("tools_used:", trace["tools_used"])
    print("latency_s:", trace["latency_s"])

    cfg = load_config()
    results_dir = Path(cfg["results_dir"])
    trace_dir = results_dir / cfg.get("trace_subdir", "traces")
    trace_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trace_path = trace_dir / f"{task['id']}_{stamp}.json"
    payload = {"task": task, "trace": trace}

    if not args.no_grade:
        grades = grade_task(trace, task)
        payload["grades"] = grades
        print("passed:", grades["passed"])
        print(json.dumps(grades, indent=2))

    trace_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {trace_path}")


if __name__ == "__main__":
    main()