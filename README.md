# Ruvisa

AI-assisted skincare app (FastAPI backend + Vite/React frontend).

- **Deploy / Cloudflare / ngrok:** [DEPLOY.md](./DEPLOY.md)
- **License:** [MIT](./LICENSE)
- **Backend (API + chat agent):** `pip install -r requirements-api.txt`. The web app lives in [backend/](backend/README.md) (FastAPI + MongoDB). Full face analysis (`/analyze`) needs the heavier [requirements.txt](./requirements.txt) stack (YOLO/CV) or your existing environment.
- **LLM:** default is local Ollama with `qwen3:8b` (`ollama pull qwen3:8b`). Free hosted alternatives: set `GROQ_API_KEY` (gpt-oss-120b) or `GOOGLE_API_KEY` (Gemini Flash) — see `.env.example`. Run `python scripts/check_research_setup.py` to see what is live.
- **Review intelligence:** `compare_products` / `analyze_product_reviews` agent tools (and `GET /api/products/compare?a=&b=`) gather Sephora + Reddit + forum reviews, grade them all with `labeling/label_reviews.py`, and return a weighted 0-100 score, per-concern effectiveness, skin-type fit, and quotes.
- **Frontend:** `cd frontend && npm ci && npm run dev`
- **Agent research tools:** web search, Reddit, social trends, product reviews, and page reading work with no keys. Optional env vars: `TAVILY_API_KEY` or `BRAVE_API_KEY` (reliable search), `REDDIT_CLIENT_ID` + `REDDIT_CLIENT_SECRET` (official Reddit API). Disable with `RUVISA_RESEARCH_TOOLS=0`.
- **MCP servers:** copy `mcp_servers.example.json` to `mcp_servers.json`; their tools are added to the chat agent at API startup (needs Node/`npx`). Use `include_tools` to expose only safe tools.

**Repo:** [github.com/vanessalaurel/ruvisa](https://github.com/vanessalaurel/ruvisa)

Clone: `git clone https://github.com/vanessalaurel/ruvisa.git`
