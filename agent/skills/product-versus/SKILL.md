---
name: product-versus
description: User compares two products (X vs Y). Use compare_products with concern and skin_type from context.
---

# Product versus

## When to use

- "X vs Y", "which should I get", comparing two named products.

## Tools

1. **compare_products** — pass both product names; **always** pass the user's main concern and `skin_type` from context (from latest scan or profile).
2. **check_ingredient_safety** — only if they ask about breakouts, sensitivity, or fragrance on one of the two.

Avoid extra **web_search** unless products are not in catalog and compare fails.

## Reply shape

- Decision scores and confidence from the tool.
- Strongest quote per side (cite source).
- Clear recommendation for **this user's** concern, not generic "both are fine."