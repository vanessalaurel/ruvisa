"""Show which LLM provider and research sources are live with the current .env.

Usage:
    python scripts/check_research_setup.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")


def ok(label, good, detail=""):
    print(f"  [{'OK' if good else '--'}] {label}" + (f"  {detail}" if detail else ""))


def main():
    from agent.llm import get_default_model, get_provider

    provider = get_provider()
    print(f"\nLLM: provider={provider} model={get_default_model(provider)}")
    if provider == "ollama":
        import httpx

        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        try:
            tags = httpx.get(f"{base}/api/tags", timeout=3).json().get("models", [])
            names = [m["name"] for m in tags]
            want = get_default_model(provider)
            ok("Ollama reachable", True, f"{len(names)} models")
            ok(f"model '{want}' pulled", any(n == want or n.startswith(want.split(':')[0]) for n in names),
               "" if names else f"run: ollama pull {want}")
        except Exception as e:
            ok("Ollama reachable", False, f"{e} — install from https://ollama.com then `ollama pull qwen3:8b`")

    print("\nWeb search:")
    ok("Tavily key", bool(os.environ.get("TAVILY_API_KEY")))
    ok("Brave key", bool(os.environ.get("BRAVE_API_KEY")))
    if not (os.environ.get("TAVILY_API_KEY") or os.environ.get("BRAVE_API_KEY")):
        print("       using keyless metasearch fallback (flaky; fine for dev)")

    print("\nReddit:")
    from agent import research_tools as rt

    if rt._reddit_api_enabled():
        try:
            data = rt._reddit_get("/r/SkincareAddiction/top", {"t": "day", "limit": 1})
            post = rt._reddit_posts(data)[0]
            ok("official API", True, f"top post today: '{post['title'][:50]}' ({post['score']} upvotes)")
        except Exception as e:
            ok("official API", False, str(e)[:120])
    else:
        ok("official API", False, "no REDDIT_CLIENT_ID/SECRET — upvotes, comments and live 'top' unavailable;"
                                  " falling back to web search of reddit.com")

    print("\nMCP:")
    from agent.mcp_client import load_mcp_config

    conns, _ = load_mcp_config()
    ok("mcp_servers.json", bool(conns), ", ".join(conns) if conns else "none configured (optional)")
    print()


if __name__ == "__main__":
    main()
