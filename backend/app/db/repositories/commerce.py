"""Bag, likes, purchases, saved recommendations, and product outcomes.

Outcome scoring (did this product help?) lives here because it reads purchases
and recommendations, then writes product_outcomes.
"""

from backend.app.db.client import get_database, next_id, now_iso, public
from backend.app.db.repositories.analyses import CONCERNS, get_analysis_history, products_used_since
from backend.app.db.schema import BAG, LIKED, PRODUCT_OUTCOMES, PURCHASES, RECOMMENDATIONS


def _db():
    return get_database()


def save_recommendations(analysis_id: int, user_id: str, products: list[dict]) -> int:
    if not products:
        return 0
    docs = []
    for p in products:
        docs.append({
            "id": next_id(RECOMMENDATIONS),
            "analysis_id": analysis_id,
            "user_id": user_id,
            "product_url": p.get("product_url"),
            "product_title": p.get("title", p.get("product_title")),
            "brand": p.get("brand"),
            "category": p.get("category"),
            "similarity": p.get("cosine_similarity", p.get("similarity")),
            "price": p.get("price_value", p.get("price")),
            "created_at": now_iso(),
        })
    _db()[RECOMMENDATIONS].insert_many(docs)
    return len(docs)


def get_recommendations(user_id: str, limit: int = 20) -> list[dict]:
    rows = list(
        _db()[RECOMMENDATIONS].find({"user_id": user_id}).sort("created_at", -1).limit(limit)
    )
    analyses = {a["id"]: a for a in get_analysis_history(user_id, limit=50)}
    out = []
    for row in rows:
        item = public(row)
        scan = analyses.get(row.get("analysis_id")) or {}
        item["concern_vector"] = scan.get("concern_vector")
        item["analysis_date"] = scan.get("created_at")
        out.append(item)
    return out


def save_purchase(user_id: str, product_url: str,
                  product_title: str | None = None, price: float | None = None) -> int:
    purchase_id = next_id(PURCHASES)
    _db()[PURCHASES].insert_one({
        "id": purchase_id,
        "user_id": user_id,
        "product_url": product_url,
        "product_title": product_title,
        "price": price,
        "purchased_at": now_iso(),
    })
    return purchase_id


def get_purchase_history(user_id: str, limit: int = 20) -> list[dict]:
    rows = _db()[PURCHASES].find({"user_id": user_id}).sort("purchased_at", -1).limit(limit)
    return [public(r) for r in rows]


def get_purchased_product_urls(user_id: str) -> set[str]:
    rows = _db()[PURCHASES].find(
        {"user_id": user_id, "product_url": {"$nin": [None, ""]}},
        {"product_url": 1},
    )
    return {r["product_url"] for r in rows}


def add_to_bag(user_id: str, product_url: str, product_title: str | None = None,
               brand: str | None = None, price: float | None = None,
               image_url: str | None = None) -> int:
    existing = _db()[BAG].find_one({"user_id": user_id, "product_url": product_url})
    if existing:
        return existing.get("id") or 0
    bag_id = next_id(BAG)
    _db()[BAG].insert_one({
        "id": bag_id,
        "user_id": user_id,
        "product_url": product_url,
        "product_title": product_title,
        "brand": brand,
        "price": price,
        "image_url": image_url,
        "added_at": now_iso(),
    })
    return bag_id


def remove_from_bag(user_id: str, product_url: str) -> bool:
    result = _db()[BAG].delete_one({"user_id": user_id, "product_url": product_url})
    return result.deleted_count > 0


def get_bag(user_id: str) -> list[dict]:
    rows = _db()[BAG].find({"user_id": user_id}).sort("added_at", -1)
    return [public(r) for r in rows]


def toggle_like(user_id: str, product_url: str, product_title: str | None = None,
                brand: str | None = None, price: float | None = None,
                image_url: str | None = None) -> bool:
    """Return True if the product is now liked, False if the like was removed."""
    col = _db()[LIKED]
    existing = col.find_one({"user_id": user_id, "product_url": product_url})
    if existing:
        col.delete_one({"_id": existing["_id"]})
        return False
    col.insert_one({
        "id": next_id(LIKED),
        "user_id": user_id,
        "product_url": product_url,
        "product_title": product_title,
        "brand": brand,
        "price": price,
        "image_url": image_url,
        "liked_at": now_iso(),
    })
    return True


def get_liked(user_id: str) -> list[dict]:
    rows = _db()[LIKED].find({"user_id": user_id}).sort("liked_at", -1)
    return [public(r) for r in rows]


def get_liked_urls(user_id: str) -> set[str]:
    return {r["product_url"] for r in _db()[LIKED].find({"user_id": user_id}, {"product_url": 1})}


def save_product_outcome(
    user_id: str, product_url: str, analysis_before: int, analysis_after: int,
    concern_deltas: dict, outcome: str,
) -> int:
    outcome_id = next_id(PRODUCT_OUTCOMES)
    _db()[PRODUCT_OUTCOMES].insert_one({
        "id": outcome_id,
        "user_id": user_id,
        "product_url": product_url,
        "analysis_before": analysis_before,
        "analysis_after": analysis_after,
        "concern_deltas": concern_deltas,
        "outcome": outcome,
        "created_at": now_iso(),
    })
    return outcome_id


def get_product_outcomes(user_id: str) -> list[dict]:
    rows = _db()[PRODUCT_OUTCOMES].find({"user_id": user_id}).sort("created_at", -1)
    return [public(r) for r in rows]


def _latest_outcome_per_product(user_id: str) -> dict[str, dict]:
    latest = {}
    for outcome in get_product_outcomes(user_id):
        url = outcome.get("product_url")
        if url and url not in latest:
            latest[url] = outcome
    return latest


def get_failed_product_urls(user_id: str) -> dict[str, dict]:
    return {
        url: {"concern_deltas": o.get("concern_deltas", {}), "outcome": o["outcome"]}
        for url, o in _latest_outcome_per_product(user_id).items()
        if o.get("outcome") in ("worsened", "mixed", "no_change")
    }


def get_improved_product_urls(user_id: str) -> dict[str, dict]:
    return {
        url: {"concern_deltas": o.get("concern_deltas", {}), "outcome": o["outcome"]}
        for url, o in _latest_outcome_per_product(user_id).items()
        if o.get("outcome") == "improved"
    }


def evaluate_product_outcomes(user_id: str) -> dict:
    """Compare the last two scans and label each product used between them."""
    analyses = get_analysis_history(user_id, limit=2)
    if len(analyses) < 2:
        return {"evaluated_count": 0, "outcomes": [], "reason": "Need at least 2 scans"}

    latest, previous = analyses[0], analyses[1]
    cv_new = latest.get("concern_vector") or []
    cv_old = previous.get("concern_vector") or []
    if len(cv_new) != 7 or len(cv_old) != 7:
        return {"evaluated_count": 0, "outcomes": [], "reason": "Invalid concern vectors"}

    deltas = {c: round(cv_new[i] - cv_old[i], 4) for i, c in enumerate(CONCERNS)}
    worsened = sum(1 for d in deltas.values() if d > 0.03)
    improved = sum(1 for d in deltas.values() if d < -0.03)
    if worsened > improved:
        outcome = "worsened"
    elif improved > worsened:
        outcome = "improved"
    elif worsened == 0 and improved == 0:
        outcome = "no_change"
    else:
        outcome = "mixed"

    evaluated = []
    for url in products_used_since(user_id, previous.get("created_at") or ""):
        save_product_outcome(user_id, url, previous["id"], latest["id"], deltas, outcome)
        evaluated.append({"product_url": url, "concern_deltas": deltas, "outcome": outcome})
    return {"evaluated_count": len(evaluated), "outcomes": evaluated, "deltas": deltas}
