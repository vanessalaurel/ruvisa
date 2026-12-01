"""Shared: load tasks, run agent once, build trace dict."""
from __future__ import annotations

import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from agent.graph import _build_user_context
from agent.llm import get_default_model, get_llm, get_provider
from agent.prompts import SYSTEM_PROMPT
from agent.tools import ALL_TOOLS

EVALS_DIR = Path(__file__).resolve().parent


def load_config() -> dict:
    return json.loads((EVALS_DIR / "config.json").read_text(encoding="utf-8"))


def load_tasks() -> list[dict]:
    tasks = []
    for line in (EVALS_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tasks.append(json.loads(line))
    return tasks


def load_task(task_id: str) -> dict:
    for t in load_tasks():
        if t.get("id") == task_id:
            return t
    raise KeyError(f"Unknown task id {task_id!r}")


def _msg_kind(m) -> str:
    return getattr(m, "type", m.__class__.__name__.replace("Message", "").lower())


def _serialize_message(m, step: int) -> dict:
    row = {"step": step, "kind": _msg_kind(m)}
    content = getattr(m, "content", None)
    if content is not None:
        text = str(content) if not isinstance(content, list) else json.dumps(content)
        row["content_preview"] = text[:3000]
        row["content_len"] = len(text)
    if getattr(m, "tool_calls", None):
        row["tool_calls"] = [
            {"name": tc.get("name"), "args": tc.get("args") or {}}
            for tc in m.tool_calls
        ]
    if _msg_kind(m) == "tool":
        row["tool_name"] = getattr(m, "name", None)
    return row


async def run_agent_trace(user_id: str, message: str, *, grounded: bool) -> dict:
    tools = ALL_TOOLS if grounded else []
    graph = create_react_agent(
        get_llm(),
        tools=tools,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
    )
    ctx = _build_user_context(user_id)
    full = ctx + "User message: " + message

    t0 = time.perf_counter()
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=full)]},
        config={"configurable": {"thread_id": f"eval-{user_id}"}},
    )
    latency = time.perf_counter() - t0

    steps = []
    tools_used = []
    for i, m in enumerate(result["messages"], start=1):
        row = _serialize_message(m, i)
        steps.append(row)
        for tc in row.get("tool_calls") or []:
            tools_used.append(tc["name"])

    ai = [m for m in result["messages"] if _msg_kind(m) == "ai" and getattr(m, "content", None)]
    response = ai[-1].content if ai else ""
    if isinstance(response, list):
        response = json.dumps(response)

    return {
        "user_id": user_id,
        "message": message,
        "grounded": grounded,
        "provider": get_provider(),
        "model": get_default_model(),
        "latency_s": round(latency, 3),
        "tools_used": tools_used,
        "steps": steps,
        "final_response": response,
    }