"""LangGraph agent graph: ReAct-style tool-calling loop."""

import asyncio
import logging
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from .llm import get_llm
from .mcp_client import load_mcp_tools
from .prompts import build_system_prompt
from .skills.loader import select_skills
from .research_tools import RESEARCH_TOOLS
from .review_aggregator import AGGREGATOR_TOOLS
from .tools import ALL_TOOLS

logger = logging.getLogger(__name__)

_graph_cache: dict = {}
_mcp_tools: list | None = None
_mcp_lock = asyncio.Lock()


def _research_enabled() -> bool:
    return os.environ.get("RUVISA_RESEARCH_TOOLS", "1").lower() not in ("0", "false", "no")


def _merge_tools(extra_tools: list) -> list:
    tools = list(ALL_TOOLS)
    if _research_enabled():
        tools += RESEARCH_TOOLS + AGGREGATOR_TOOLS
    names = {t.name for t in tools}
    for t in extra_tools:
        if t.name in names:
            logger.warning("Skipping MCP tool '%s': name clashes with an existing tool", t.name)
            continue
        names.add(t.name)
        tools.append(t)
    return tools


def build_graph(
    model: str | None = None,
    extra_tools: list | None = None,
    skill_ids: tuple[str, ...] = (),
):
    extra_tools = extra_tools or []
    key = (model or "default", tuple(t.name for t in extra_tools), skill_ids)
    if key in _graph_cache:
        return _graph_cache[key]

    llm = get_llm(model=model)
    system = build_system_prompt(list(skill_ids))
    graph = create_react_agent(
        llm,
        tools=_merge_tools(extra_tools),
        prompt=SystemMessage(content=system),
    )
    _graph_cache[key] = graph
    return graph


async def get_mcp_tools() -> list:
    """Connect to configured MCP servers once per process and cache their tools."""
    global _mcp_tools
    if _mcp_tools is None:
        async with _mcp_lock:
            if _mcp_tools is None:
                _mcp_tools = await load_mcp_tools()
    return _mcp_tools


def _build_user_context(user_id: str) -> str:
    """Build rich context string from user profile, latest scan results, purchases, and improvement."""
    import db.crud as crud
    import json

    concern_names = [
        "acne", "comedonal_acne", "pigmentation",
        "acne_scars_texture", "pores", "redness", "wrinkles",
    ]

    analyses = crud.get_analysis_history(user_id, limit=10)
    purchases = crud.get_purchase_history(user_id, limit=10)
    improvement = crud.compute_skin_improvement(user_id)
    user = crud.get_user(user_id)

    # Tools require the exact DB user_id; the model must not guess from display name.
    parts = [
        f"[AUTHENTICATED_USER_ID — pass this EXACT string as user_id to compare_analyses, "
        f"get_user_profile, recommend_products, evaluate_outcomes, track_purchase, etc.: {user_id}]",
    ]

    if not user:
        parts.append(
            f"[Profile row missing but analyses may exist | Total scans in DB: {len(analyses)} | "
            f"Total purchases: {len(purchases)}]"
        )
        if len(analyses) >= 2:
            parts.append(
                "[This user has at least 2 face scans — you CAN call compare_analyses with the "
                "AUTHENTICATED_USER_ID above.]"
            )
        return "\n".join(parts) + "\n\n"

    parts.append(
        f"[User: {user.get('name') or user_id} | Skin type: {user.get('skin_type') or 'not set'} | "
        f"Total scans: {len(analyses)} | Total purchases: {len(purchases)}]",
    )

    if analyses:
        latest = analyses[0]
        cv = latest.get("concern_vector", [])
        if isinstance(cv, str):
            try:
                cv = json.loads(cv)
            except (json.JSONDecodeError, TypeError):
                cv = []

        if cv and len(cv) == 7:
            overall = max(20, min(98, int(100 - (sum(cv) / 7) * 80)))
            concern_strs = []
            for c, v in zip(concern_names, cv):
                if v > 0.05:
                    concern_strs.append(f"{c}={v:.2f}")
            parts.append(
                f"[Latest scan ({latest.get('created_at', 'unknown')}): "
                f"skin score={overall}/100, concerns: {', '.join(concern_strs) if concern_strs else 'none detected'}]"
            )

        acne_s = latest.get("acne_summary", {})
        if isinstance(acne_s, str):
            try:
                acne_s = json.loads(acne_s)
            except (json.JSONDecodeError, TypeError):
                acne_s = {}
        if acne_s.get("total_detections"):
            region_info = ""
            regions = acne_s.get("regions", {})
            if regions:
                region_info = ", ".join(f"{r}: {d.get('count', 0)} lesions" for r, d in regions.items() if d.get("count", 0) > 0)
            parts.append(
                f"[Acne: {acne_s['total_detections']} total lesions. "
                f"Severity: {acne_s.get('severity_distribution', {})}. "
                f"Regions: {region_info or 'n/a'}]"
            )

        wrinkle_s = latest.get("wrinkle_summary", {})
        if isinstance(wrinkle_s, str):
            try:
                wrinkle_s = json.loads(wrinkle_s)
            except (json.JSONDecodeError, TypeError):
                wrinkle_s = {}
        if wrinkle_s.get("wrinkle_pct", 0) > 0 or wrinkle_s.get("severity", "none") != "none":
            wr = wrinkle_s.get("wrinkle_regions", {})
            wr_details = ", ".join(
                f"{r}: {d.get('wrinkle_pct', 0):.2f}% ({d.get('severity', 'none')})"
                for r, d in wr.items()
            ) if wr else "n/a"
            parts.append(
                f"[Wrinkles: overall {wrinkle_s.get('wrinkle_pct', 0):.2f}% coverage, "
                f"severity={wrinkle_s.get('severity', 'none')} ({wrinkle_s.get('severity_score', 0)}/3). "
                f"Regions: {wr_details}]"
            )

    if improvement:
        imp = improvement["improvement_pct"]
        direction = "improved" if imp > 0 else "worsened" if imp < 0 else "unchanged"
        parts.append(
            f"[Skin progress: {direction} {abs(imp):.1f}% since last scan "
            f"(score {improvement['previous_score']} → {improvement['latest_score']})]"
        )

    if purchases:
        titles = [p.get("product_title") or p.get("product_url", "")[:40] for p in purchases[:5]]
        parts.append(f"[Recent purchases: {', '.join(titles)}]")

    if len(analyses) >= 2:
        parts.append(
            "[At least 2 face scans on file — call compare_analyses with the AUTHENTICATED_USER_ID above "
            "when the user asks about skin journey, comparing scans, or progress over time.]"
        )

    return "\n".join(parts) + "\n\n"


async def invoke_agent(
    user_id: str,
    message: str,
    model: str | None = None,
    inject_user_context: bool = True,
    skill_ids: list[str] | None = None,
) -> dict:
    """Returns {"response": str, "tools_used": list[dict], "skills": list[str]}"""
    user_text = message
    if inject_user_context:
        context = _build_user_context(user_id)
        if context:
            user_text = context + "User message: " + message

    chosen = skill_ids if skill_ids is not None else select_skills(message)
    if os.environ.get("RUVISA_LOG_SKILLS", "").lower() in ("1", "true", "yes"):
        logger.info("Agent skills selected: %s (message=%r)", chosen, message[:120])

    graph = build_graph(
        model=model,
        extra_tools=await get_mcp_tools(),
        skill_ids=tuple(chosen),
    )
    message = user_text

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=message)]},
        config={"configurable": {"thread_id": user_id}},
    )

    tools_used = []
    for m in result["messages"]:
        if m.type == "ai" and hasattr(m, "tool_calls") and m.tool_calls:
            for tc in m.tool_calls:
                tools_used.append({
                    "name": tc.get("name", "unknown"),
                    "args": {k: str(v)[:100] for k, v in (tc.get("args") or {}).items()},
                })

    ai_messages = [m for m in result["messages"] if m.type == "ai" and m.content]
    response = ai_messages[-1].content if ai_messages else "I wasn't able to generate a response. Could you rephrase your question?"

    return {"response": response, "tools_used": tools_used, "skills": chosen}
