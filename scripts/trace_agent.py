"""Run one agent question and print the full message trace (learn where it goes wrong).

This is the teaching companion to scripts/eval_agent.py:
  - eval_agent.py  → many questions, aggregate scores
  - trace_agent.py → one question, every step visible

Usage (from repo root, Mongo + Ollama running):
  PYTHONPATH=. RUVISA_LLM_PROVIDER=ollama .venv/bin/python scripts/trace_agent.py --id Q1
  PYTHONPATH=. .venv/bin/python scripts/trace_agent.py --message "Recommend acne products" --user YOUR_USER_ID
  PYTHONPATH=. .venv/bin/python scripts/trace_agent.py --id Q1 --no-tools   # hallucination ablation

Writes a JSON trace under docs/agent_traces/<id>_<timestamp>.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from agent.graph import _build_user_context
from agent.llm import get_default_model, get_provider
from agent.prompts import SYSTEM_PROMPT
from agent.tools import ALL_TOOLS
from scripts.eval_agent import (
    QUERIES,
    candidate_in_catalog,
    extract_product_candidates,
    load_catalog_norm,
)


def _msg_kind(m) -> str:
    return getattr(m, "type", m.__class__.__name__.replace("Message", "").lower())


def _serialize_message(m, step: int) -> dict:
    row = {"step": step, "kind": _msg_kind(m)}
    content = getattr(m, "content", None)
    if content is not None:
        if isinstance(content, list):
            row["content"] = content
        else:
            text = str(content)
            row["content_preview"] = text[:2000]
            row["content_len"] = len(text)
    if getattr(m, "tool_calls", None):
        row["tool_calls"] = [
            {"name": tc.get("name"), "args": tc.get("args") or {}}
            for tc in m.tool_calls
        ]
    if _msg_kind(m) == "tool":
        row["tool_name"] = getattr(m, "name", None)
    return row


def _print_step(row: dict) -> None:
    print(f"\n--- Step {row['step']}: {row['kind']} ---")
    if row.get("tool_calls"):
        for tc in row["tool_calls"]:
            args = json.dumps(tc["args"], ensure_ascii=False)[:400]
            print(f"  CALL {tc['name']}({args})")
    if row.get("tool_name"):
        print(f"  TOOL RESULT from {row['tool_name']}")
    prev = row.get("content_preview") or ""
    if prev:
        lines = prev.splitlines()
        show = "\n".join(lines[:40])
        if len(lines) > 40:
            show += f"\n... ({len(lines) - 40} more lines)"
        print(show)


def _hallucination_report(response: str, catalog) -> list[dict]:
    out = []
    for cand in extract_product_candidates(response):
        ok = candidate_in_catalog(cand, catalog)
        out.append({"candidate": cand, "in_catalog": ok, "likely_hallucination": not ok})
    return out


async def run_trace(user_id: str, message: str, grounded: bool) -> dict:
    llm = __import__("agent.llm", fromlist=["get_llm"]).get_llm()
    tools = ALL_TOOLS if grounded else []
    graph = create_react_agent(
        llm, tools=tools, prompt=SystemMessage(content=SYSTEM_PROMPT)
    )
    ctx = _build_user_context(user_id)
    full = ctx + "User message: " + message

    t0 = time.perf_counter()
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=full)]},
        config={"configurable": {"thread_id": f"trace-{user_id}"}},
    )
    latency = time.perf_counter() - t0

    steps = []
    tools_used = []
    for i, m in enumerate(result["messages"], start=1):
        row = _serialize_message(m, i)
        steps.append(row)
        _print_step(row)
        for tc in row.get("tool_calls") or []:
            tools_used.append(tc["name"])

    ai = [m for m in result["messages"] if _msg_kind(m) == "ai" and getattr(m, "content", None)]
    response = ai[-1].content if ai else ""
    if isinstance(response, list):
        response = str(response)
    catalog = load_catalog_norm()
    hall = _hallucination_report(response, catalog)

    print("\n=== SUMMARY ===")
    print(f"latency_s={latency:.2f}  tools_used={tools_used}  grounded={grounded}")
    print(f"provider={get_provider()}  model={get_default_model()}")
    if hall:
        print("Product-like names in final answer:")
        for h in hall:
            tag = "OK (catalog)" if h["in_catalog"] else "SUSPECT (not in catalog)"
            print(f"  - {h['candidate']!r} → {tag}")
    else:
        print("No product-like names detected in final answer (heuristic).")

    return {
        "user_id": user_id,
        "message": message,
        "grounded": grounded,
        "provider": get_provider(),
        "model": get_default_model(),
        "latency_s": round(latency, 3),
        "tools_used": tools_used,
        "steps": steps,
        "final_response": response[:8000],
        "hallucination_check": hall,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Trace one Ruvisa agent run step by step.")
    ap.add_argument("--id", help="Query id from eval_agent QUERIES (e.g. Q1)")
    ap.add_argument("--message", help="Custom user message")
    ap.add_argument("--user", help="user_id (required with --message)")
    ap.add_argument("--no-tools", action="store_true", help="Run without catalog tools")
    ap.add_argument("--out-dir", default="docs/agent_traces")
    args = ap.parse_args()

    if args.id:
        q = next((x for x in QUERIES if x["id"] == args.id), None)
        if not q:
            raise SystemExit(f"Unknown --id {args.id!r}. Pick one of: {[x['id'] for x in QUERIES]}")
        user_id, message = q["user"], q["msg"]
        qid = args.id
    elif args.message and args.user:
        user_id, message = args.user, args.message
        qid = "custom"
    else:
        raise SystemExit("Use --id Q1 or both --message and --user")

    print(f"Tracing query {qid}: {message!r}")
    trace = asyncio.run(run_trace(user_id, message, grounded=not args.no_tools))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"{qid}_{stamp}.json"
    out_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote full trace → {out_path}")


if __name__ == "__main__":
    main()