#!/usr/bin/env python3
"""Load the product catalog into MongoDB.

The filename still says sqlite because older docs use this command.
It now writes to MongoDB (see backend/README.md).

    python scripts/migrate_products_to_sqlite.py
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db.repositories.catalog import upsert_product, upsert_review_scores  # noqa: E402
from backend.app.db.schema import ensure_indexes  # noqa: E402

PRODUCTS_JSONL = PROJECT_ROOT / "labeling" / "products_evidence_labeled.jsonl"
REVIEW_SCORES_JSON = PROJECT_ROOT / "labeling" / "product_review_scores.json"


def migrate(products_jsonl: Path | None = None, review_scores_json: Path | None = None):
    products_jsonl = products_jsonl or PRODUCTS_JSONL
    review_scores_json = review_scores_json or REVIEW_SCORES_JSON
    ensure_indexes()

    if not products_jsonl.exists():
        print(f"Products file not found: {products_jsonl}")
        return
    count = 0
    with open(products_jsonl) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            upsert_product(json.loads(line))
            count += 1
    print(f"Migrated {count} products")

    if not review_scores_json.exists():
        print(f"Review scores file not found: {review_scores_json}")
        return
    with open(review_scores_json) as handle:
        scores = json.load(handle)
    for url, data in scores.items():
        upsert_review_scores(url, data)
    print(f"Migrated {len(scores)} product review scores")
    print("Done. Restart the API so in-memory product caches reload.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Load products + review scores into MongoDB")
    ap.add_argument("--products-jsonl", type=Path, default=None)
    ap.add_argument("--review-scores-json", type=Path, default=None)
    args = ap.parse_args()
    migrate(products_jsonl=args.products_jsonl, review_scores_json=args.review_scores_json)
