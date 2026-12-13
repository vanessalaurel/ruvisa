---
name: brand-concierge
description: User asks for products from one brand (Anua, CeraVe, etc.). recommend_products with brand= set, then explain top pick.
---

# Brand concierge

## When to use

- User names a brand or asks "best [Brand] for my skin".

## Tool order

1. **recommend_products** — set `brand` to the requested name; `user_id`, `skin_type`, concern scores from context; optional `budget`, `top_n`.
2. **explain_recommendation** — for the **top** product from that list, same concern scores.

## Rules

- Do **not** recommend other brands unless the user asks for alternatives.
- Tie picks to their scan concerns and skin type; mention key actives.

## Reply shape

- One hero product + why (from explain_recommendation).
- 2–3 honorable mentions from the same brand if relevant.