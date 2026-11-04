"""Load tools from external MCP servers so the agent can use them alongside built-in tools.

Servers are declared in mcp_servers.json at the repo root (override with RUVISA_MCP_CONFIG).
See mcp_servers.example.json. "${VAR}" values are expanded from the environment, and servers
with "enabled": false or with unset env vars are skipped. Chat users can steer the agent, so
expose only safe tools per server with "include_tools" (allowlist) or "exclude_tools".
"""

import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)\}")


class _MissingEnv(Exception):
    pass


def _expand(value):
    if isinstance(value, str):
        def sub(m):
            v = os.environ.get(m.group(1))
            if not v:
                raise _MissingEnv(m.group(1))
            return v
        return _ENV_REF.sub(sub, value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def load_mcp_config() -> tuple[dict, dict]:
    """Return (connections for MultiServerMCPClient, per-server tool filters)."""
    path = Path(os.environ.get("RUVISA_MCP_CONFIG", PROJECT_ROOT / "mcp_servers.json"))
    if not path.exists():
        return {}, {}
    raw = json.loads(path.read_text()).get("servers", {})
    connections, filters = {}, {}
    for name, cfg in raw.items():
        if not cfg.pop("enabled", True):
            continue
        cfg.pop("description", None)
        filters[name] = (set(cfg.pop("include_tools", []) or []), set(cfg.pop("exclude_tools", []) or []))
        try:
            cfg = _expand(cfg)
        except _MissingEnv as e:
            logger.info("MCP server '%s' skipped: env var %s not set", name, e)
            continue
        cfg.setdefault("transport", "stdio" if "command" in cfg else "streamable_http")
        if cfg["transport"] == "stdio":
            cfg["env"] = {**os.environ, **cfg.get("env", {})}
        connections[name] = cfg
    return connections, filters


async def load_mcp_tools() -> list:
    """Return LangChain tools from every configured MCP server; a failing server is skipped."""
    if os.environ.get("RUVISA_MCP_ENABLED", "1").lower() in ("0", "false", "no"):
        return []
    connections, filters = load_mcp_config()
    if not connections:
        return []
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError:
        logger.warning("mcp_servers.json found but langchain-mcp-adapters is not installed")
        return []

    tools = []
    for name, conn in connections.items():
        try:
            server_tools = await MultiServerMCPClient({name: conn}).get_tools()
        except Exception:
            logger.exception("MCP server '%s' failed to load; continuing without it", name)
            continue
        include, exclude = filters.get(name, (set(), set()))
        server_tools = [
            t for t in server_tools
            if (not include or t.name in include) and t.name not in exclude
        ]
        logger.info("MCP server '%s': %d tools (%s)", name, len(server_tools),
                    ", ".join(t.name for t in server_tools))
        tools.extend(server_tools)
    return tools
