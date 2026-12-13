---
name: routine-builder
description: User wants a full skincare routine (multiple steps together). Use recommend_routine; explain conflicts and coverage.
---

# Routine builder

## When to use

- "Full routine", "complete routine", "what should I use together", morning/night routine, all five steps.

## Tools

1. **recommend_routine** — primary. Pass `user_id`, `skin_type`, concern scores from scan context, optional `budget`.
2. **explain_recommendation** — optional on serum or SPF if user wants depth on one step.

Do **not** call five separate `recommend_products` unless `recommend_routine` fails.

## Explain to the user

- One product per category: Cleanser → Toner → Serum → Moisturizer → SPF.
- Optimizer avoids conflicting actives (e.g. retinol + strong AHA in same routine).
- Maximizes concern **coverage** across the set, not five random bestsellers.

## Anti-patterns

- Do not mix in **web_search** for purchase items — routine products must be from the catalog.
- If budget is tight, say which step to splurge on (usually serum + SPF).