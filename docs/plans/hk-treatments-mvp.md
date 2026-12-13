# HK beauty treatments — January MVP

This doc is the working spec for clinic + treatment recommendations in Hong Kong. Skincare **products** and in-clinic **treatments** stay **independent** after a face scan.

## User flow

1. User completes face scan → `concern_vector` (7 floats).
2. Home shows **two blocks**:
   - **Skincare** — existing `recommend_engine` (Mongo `products`).
   - **Treatments in HK** — `treat_recommend_engine` (Mongo clinics + offerings).
3. User sets **budget (HKD)** on the treatment block; results refresh via API.

```
Scan → concern_vector ─┬→ product recommender → skincare cards
                       └→ treatment matcher   → treatment + best clinic per type
```

## Data collections (Mongo)

See [`backend/app/db/schema.py`](../../backend/app/db/schema.py) for names and indexes.

| Collection | Purpose |
|------------|---------|
| `clinics` | Name, district, address, website |
| `treatments` | Canonical types (`hifu`, `botox`, …), concern tags, budget band |
| `clinic_offerings` | Per clinic per treatment: price, expertise_score, why |
| `clinic_review_scores` | Aggregated score + quote + sources (no raw review dumps) |
| `user_treatment_prefs` | Optional per-user budget / districts |

**Free-tier caps:** ≤30 clinics, ≤20 treatment types, ≤200 offerings. No HTML blobs.

## Seed data (January)

Edit [`data/hk_clinics_seed.csv`](../../data/hk_clinics_seed.csv), then:

```bash
PYTHONPATH=. .venv/bin/python scripts/import_hk_clinics.py
```

## Concern → treatment rules

Edit [`data/treatment_concern_rules.json`](../../data/treatment_concern_rules.json). Matcher multiplies rule weight × concern score and picks top treatment keys.

## API

- **Analyze** (`POST /api/analyze`) — may include `treat_recommend_engine` when `budget_hkd` form field is set (default 8000).
- **Refresh treatments** — `GET /api/treatments/recommend?budget_hkd=&concern_acne=…` or POST with `concern_vector` JSON.

## UI

- [`frontend/src/store.jsx`](../../frontend/src/store.jsx) — `TreatmentShelf` under skincare on desktop home.
- Disclaimer: informational only, not medical advice.

## Phase 2 scraping (after launch)

One source at a time: clinic sites → Sassy HK listicles → Reddit/Yelp → run reviews through `label_reviews.py`. Agent writes `clinic_review_scores` only.

## Files you own vs scaffold

| You fill | Scaffold |
|----------|----------|
| CSV rows, concern rules JSON | Import script, matcher, API, UI shell |