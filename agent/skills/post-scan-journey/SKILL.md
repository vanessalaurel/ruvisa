---
name: post-scan-journey
description: After a scan or when the user asks about skin progress, journey, or whether skin improved. Use compare_analyses, evaluate_outcomes, then recommend_products or recommend_routine.
---

# Post-scan journey

## When to use

- User mentions a new scan, progress, journey, better/worse, or "what should I use now" after scanning.
- Context shows **Total scans ≥ 2** and they want comparison.

## Required tool order

1. **compare_analyses** — use the exact `AUTHENTICATED_USER_ID` from context.
2. **evaluate_outcomes** — same `user_id` when the user implies a **new** scan since last recommendations (or context says they just scanned).
3. **get_user_profile** — only if purchases/history are unclear before recommending.
4. **recommend_products** OR **recommend_routine** — if they asked for a full routine, prefer `recommend_routine`; otherwise `recommend_products` with concern scores from latest scan context.

Optional: **explain_recommendation** for the top pick if they ask "why".

## Do not

- Call **track_purchase** unless the user says they bought something.
- Skip **evaluate_outcomes** when they clearly completed a new scan — adaptive penalties depend on it.

## Branching (what to say + how to recommend)

| Compare result | Emphasis |
|----------------|----------|
| Main concern improved | Celebrate; `recommend_products` can reinforce what's working; mention adaptive engine keeping helpful products |
| Main concern worsened | Name the concern; `recommend_products` — explain penalized products and **different actives** |
| Mixed | Per-concern: what's better vs still struggling |
| Only one scan | No compare narrative; use latest scan concerns + `recommend_products` |

## Reply structure

1. Progress summary (numbers + concerns that moved).
2. What that means for products they may have tried (outcomes).
3. Top recommendations + one-line why (ingredients / evidence).
4. Realistic timeline (weeks, not days).