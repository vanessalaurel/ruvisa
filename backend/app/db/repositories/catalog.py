"""Product catalog and the precomputed review-score rows.

The recommender wants {product_url: full product dict}. We store that dict
under `data` and keep category_name / rating beside it so list and trending
queries do not unpack every product.
"""

import re

from backend.app.db.client import get_database
from backend.app.db.schema import PRODUCT_REVIEW_SCORES, PRODUCTS


def _products():
    return get_database()[PRODUCTS]


def _scores():
    return get_database()[PRODUCT_REVIEW_SCORES]


def count_catalog_rows() -> tuple[int, int]:
    return _products().count_documents({}), _scores().count_documents({})


def get_all_products() -> dict:
    out = {}
    for row in _products().find({}, {"data": 1}):
        data = row.get("data")
        url = row.get("_id")
        if isinstance(data, dict) and url:
            out[url] = data
    return out


def get_all_product_review_scores() -> dict:
    return {
        row["_id"]: row.get("data") or {}
        for row in _scores().find({})
        if row.get("_id") and isinstance(row.get("data"), dict)
    }


_CARD_PROJECTION = {
    "_id": 0,
    "data.product_url": 1,
    "data.brand": 1,
    "data.title": 1,
    "data.category": 1,
    "data.price": 1,
    "data.price_value": 1,
    "data.rating": 1,
    "data.review_count": 1,
    "data.image_url": 1,
}


def get_products_paginated(
    category: str | None = None,
    limit: int = 100,
    offset: int = 0,
    q: str | None = None,
    max_price: float | None = None,
    slim: bool = False,
) -> tuple[list[dict], int, list[str]]:
    query = {}
    if category:
        query["category_name"] = {"$regex": f"^{re.escape(category)}$", "$options": "i"}
    text = (q or "").strip()
    if text:
        safe = re.escape(text)
        query["$or"] = [
            {"title": {"$regex": safe, "$options": "i"}},
            {"brand": {"$regex": safe, "$options": "i"}},
            {"category_name": {"$regex": safe, "$options": "i"}},
            {"data.what_it_does": {"$regex": safe, "$options": "i"}},
            {"data.ingredients": {"$regex": safe, "$options": "i"}},
        ]
    if max_price is not None:
        query["price_value"] = {"$lte": float(max_price)}
    total = _products().count_documents(query)
    projection = _CARD_PROJECTION if slim else {"data": 1}
    rows = (
        _products()
        .find(query, projection)
        .sort("rating", -1)
        .skip(offset)
        .limit(limit)
    )
    items = [r["data"] for r in rows if isinstance(r.get("data"), dict)]
    categories = sorted({c for c in _products().distinct("category_name") if c})
    return items, total, categories


def upsert_product(product: dict) -> None:
    url = product.get("product_url")
    if not url:
        return
    cat = product.get("category")
    category_name = cat[-1] if isinstance(cat, list) and cat else (str(cat) if cat else "Unknown")
    _products().replace_one(
        {"_id": url},
        {
            "_id": url,
            "category_name": category_name,
            "price_value": product.get("price_value"),
            "rating": product.get("rating") or 0,
            "brand": product.get("brand", ""),
            "title": product.get("title", ""),
            "data": product,
        },
        upsert=True,
    )


def upsert_review_scores(product_url: str, data: dict) -> None:
    if product_url:
        _scores().replace_one({"_id": product_url}, {"_id": product_url, "data": data}, upsert=True)


def clear_catalog() -> None:
    _products().delete_many({})
    _scores().delete_many({})
