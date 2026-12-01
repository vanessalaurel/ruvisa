#!/usr/bin/env python3
"""Copy the old SQLite file (and the JSONL catalog, if needed) into MongoDB.

Your job before running this:
  1. Install MongoDB, or create a free Atlas cluster.
  2. Put the address in .env as MONGODB_URI (see .env.example).

Then, from the repo root:

    python scripts/migrate_sqlite_to_mongo.py

Safe to run again: catalog rows are replaced, user rows are upserted by user_id.
"""

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.db.client import get_database  # noqa: E402
from backend.app.db.repositories.catalog import upsert_product, upsert_review_scores  # noqa: E402
from backend.app.db.schema import (  # noqa: E402
    ANALYSES,
    BAG,
    COUNTERS,
    LIKED,
    PRODUCT_OUTCOMES,
    PURCHASES,
    RECOMMENDATIONS,
    USER_FEEDBACK,
    USERS,
    ensure_indexes,
)

SQLITE_PATH = ROOT / "data" / "skincare.db"
PRODUCTS_JSONL = ROOT / "labeling" / "products_evidence_labeled.jsonl"
REVIEW_SCORES_JSON = ROOT / "labeling" / "product_review_scores.json"

JSON_FIELDS = {
    "users": ("concerns",),
    "analyses": ("concern_vector", "acne_summary", "wrinkle_summary", "full_report"),
    "product_outcomes": ("concern_deltas",),
}


def _load_json(value, fallback):
    if value is None or value == "":
        return fallback
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def _rows(conn: sqlite3.Connection, table: str) -> list[dict]:
    try:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]
    except sqlite3.OperationalError:
        return []


def _insert_many(name: str, docs: list[dict], key: str) -> None:
    col = get_database()[name]
    for doc in docs:
        col.replace_one({key: doc[key]}, doc, upsert=True)
    if docs and "id" in docs[0]:
        highest = max(int(d["id"]) for d in docs if d.get("id") is not None)
        get_database()[COUNTERS].update_one(
            {"_id": name},
            {"$max": {"seq": highest}},
            upsert=True,
        )
    print(f"  {name}: {len(docs)}")


def migrate_sqlite(path: Path) -> None:
    conn = sqlite3.connect(path)
    print(f"Reading {path}")

    users = []
    for row in _rows(conn, "users"):
        row["concerns"] = _load_json(row.get("concerns"), [])
        users.append(row)
    _insert_many(USERS, users, "user_id")

    analyses = []
    for row in _rows(conn, "analyses"):
        for field in JSON_FIELDS["analyses"]:
            row[field] = _load_json(row.get(field), None)
        analyses.append(row)
    _insert_many(ANALYSES, analyses, "id")

    _insert_many(RECOMMENDATIONS, _rows(conn, "recommendations"), "id")
    _insert_many(PURCHASES, _rows(conn, "purchases"), "id")
    _insert_many(BAG, _rows(conn, "bag"), "id")
    _insert_many(LIKED, _rows(conn, "liked"), "id")

    outcomes = []
    for row in _rows(conn, "product_outcomes"):
        row["concern_deltas"] = _load_json(row.get("concern_deltas"), {})
        outcomes.append(row)
    _insert_many(PRODUCT_OUTCOMES, outcomes, "id")
    _insert_many(USER_FEEDBACK, _rows(conn, "user_feedback"), "id")

    products = 0
    for row in _rows(conn, "products"):
        data = _load_json(row.get("data"), None)
        if isinstance(data, dict):
            upsert_product(data)
            products += 1
    print(f"  products: {products}")

    scores = 0
    for row in _rows(conn, "product_review_scores"):
        data = _load_json(row.get("data"), None)
        if isinstance(data, dict) and row.get("product_url"):
            upsert_review_scores(row["product_url"], data)
            scores += 1
    print(f"  product_review_scores: {scores}")
    conn.close()


def migrate_jsonl_if_catalog_empty() -> None:
    from backend.app.db.repositories.catalog import count_catalog_rows

    n_products, n_scores = count_catalog_rows()
    if n_products == 0 and PRODUCTS_JSONL.exists():
        count = 0
        with open(PRODUCTS_JSONL) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                upsert_product(json.loads(line))
                count += 1
        print(f"  products from JSONL: {count}")
    if n_scores == 0 and REVIEW_SCORES_JSON.exists():
        with open(REVIEW_SCORES_JSON) as handle:
            scores = json.load(handle)
        for url, data in scores.items():
            upsert_review_scores(url, data)
        print(f"  review scores from JSON: {len(scores)}")


def main() -> None:
    ensure_indexes()
    if SQLITE_PATH.exists():
        migrate_sqlite(SQLITE_PATH)
    else:
        print(f"No SQLite file at {SQLITE_PATH}; loading the JSONL catalog only.")
    migrate_jsonl_if_catalog_empty()
    print("Done.")


if __name__ == "__main__":
    main()
