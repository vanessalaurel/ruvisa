---
name: trends-discovery
description: User asks what's trending, viral, or popular in skincare/K-beauty. Use social_trends and optional web_search, then tie to catalog.
---

# Trends discovery

## When to use

- Trending, viral, TikTok, "what's hot", popular ingredients (PDRN, skin cycling, etc.).

## Tool order

1. **social_trends** — optional `topic` from user message or their top scan concern.
2. **web_search** — only if Reddit/web section is thin; one focused query max.
3. **read_webpage** — at most one URL when snippets are not enough.
4. **search_products** or **recommend_products** — only if user wants something to **buy**; catalog only.

## Rules

- Cite URLs; label Reddit as anecdotal vs expert/clinical sources.
- Connect trends to their skin profile when context has scan data ("if your main issue is X, trend Y may be hype for you").
- Do not claim medical outcomes from viral posts.

## Reply shape

- 2–4 trend bullets with links.
- Optional: one catalog product search if they want to shop the trend.