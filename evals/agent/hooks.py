"""Custom eval checks — this is the main file YOU edit while learning.

grade.py calls `run_custom_hooks` after the built-in checks.
Return a dict of {check_name: bool}. False = task fails that check.
"""
from __future__ import annotations

import json
import re
from typing import Any


def _tool_result_texts(steps: list[dict]) -> list[str]:
    """Collect text returned by tools from a saved trace."""
    out = []
    for row in steps:
        if row.get("kind") != "tool":
            continue
        prev = row.get("content_preview") or ""
        if prev:
            out.append(prev)
    return out


def check_products_mentioned_in_tool_output(trace: dict, task: dict) -> dict[str, bool]:
    """TODO (you implement): fail if final answer names products not present in any tool output.

    Hints:
      1. Parse product-like spans from trace["final_response"] (bold **...** is a start).
      2. Join all tool message bodies from _tool_result_texts(trace["steps"]).
      3. For each product name, require a fuzzy match inside tool text OR catalog-only tools.

    For now this returns pass=True so the harness runs before you finish it.
    """
    # -------- YOUR CODE BELOW --------
  
    _ = task
    response = trace.get("final_response") or ""
    tool_blob = "\n".join(_tool_result_texts(trace.get("steps") or []))
    bold = re.findall(r"\*\*(.+?)\*\*", response)
    if not bold:
        return {"grounded_on_tool_output": True}

    # Starter rule: every bold name must appear as substring in tool output (case-insensitive).
    ok = True
    for name in bold:
        if name.lower() not in tool_blob.lower():
            ok = False
            break
    return {"grounded_on_tool_output": ok}
    # -------- YOUR CODE ABOVE --------


def check_db_constraints(trace: dict, task: dict) -> dict[str, bool]:
    """Optional: after track_purchase tasks, assert a row exists in Mongo purchases.

    Leave as no-op until you wire a user_id meant for writes_db=true tasks.
    """
    if not task.get("writes_db"):
        return {}
    # TODO: import db.crud; assert get_purchase_history(user_id) changed
    return {"db_write_verified": True}


def run_custom_hooks(trace: dict, task: dict) -> dict[str, bool]:
    """Called by grade.py. Add more checks here as you learn."""
    grades: dict[str, bool] = {}
    grades.update(check_products_mentioned_in_tool_output(trace, task))
    grades.update(check_db_constraints(trace, task))
    return grades