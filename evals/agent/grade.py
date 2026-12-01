"""Grade one agent trace against a task spec. No LLM here — pure Python."""
from __future__ import annotations

from evals.agent.hooks import run_custom_hooks
from scripts.eval_agent import (
    candidate_in_catalog,
    extract_product_candidates,
    load_catalog_norm,
)


def grade_tool_selection(tools_used: list[str], task: dict) -> dict[str, float | bool]:
    required = set(task.get("required_tools") or [])
    used = set(tools_used or [])
    forbidden = set(task.get("forbidden_tools") or [])

    recall = len(required & used) / len(required) if required else 1.0
    full_set = required.issubset(used) if required else True
    forbidden_hit = bool(forbidden & used)

    return {
        "tool_recall": round(recall, 4),
        "tool_full_set": full_set,
        "forbidden_tool_violation": forbidden_hit,
    }


def grade_hallucination(final_response: str) -> dict[str, float | int | list]:
    catalog = load_catalog_norm()
    cands = extract_product_candidates(final_response)
    hall = [c for c in cands if not candidate_in_catalog(c, catalog)]
    rate = (len(hall) / len(cands)) if cands else None
    return {
        "n_product_like_names": len(cands),
        "n_likely_hallucination": len(hall),
        "hallucination_rate": round(rate, 4) if rate is not None else None,
        "hallucination_examples": hall[:5],
    }


def grade_task(trace: dict, task: dict) -> dict:
    """Combine automatic scores + your hooks. pass = all booleans true and no forbidden tools."""
    tools_used = trace.get("tools_used") or []
    selection = grade_tool_selection(tools_used, task)
    hall = grade_hallucination(trace.get("final_response") or "")
    custom = run_custom_hooks(trace, task)

    checks: dict[str, bool] = {
        "required_tools_ok": selection["tool_recall"] >= 1.0,
        "forbidden_ok": not selection["forbidden_tool_violation"],
    }
    checks.update(custom)

    bool_checks = {k: v for k, v in checks.items() if isinstance(v, bool)}
    passed = all(bool_checks.values()) if bool_checks else True

    return {
        "task_id": task.get("id"),
        "passed": passed,
        "selection": selection,
        "hallucination": hall,
        "custom_checks": custom,
        "latency_s": trace.get("latency_s"),
    }