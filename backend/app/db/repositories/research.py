from backend.app.db.client import get_database, next_id, now_iso, public
from backend.app.db.schema import DISCOVERIES, OFFERS

def _discoveries():
    return get_database()[DISCOVERIES]


def _offers():
    return get_database()[OFFERS]


def save_discovery(
    user_id: str,
    kind: str,
    url: str,
    name: str,
    store: str = "",
    product_key: str = "",
    product_url: str = "",
    why: str = "",
    task_id: int | None = None,
) -> dict:
    """Insert a discovery, or replace the same user + kind + url with this week's text.

    promoted stays as it was. A new document starts with promoted False.
    """
    user_id = user_id or ""
    key = {"user_id": user_id, "kind": kind, "url": url}
    existing = _discoveries().find_one(key)
    _discoveries().replace_one(
        key,
        {
            "id": existing["id"] if existing else next_id(DISCOVERIES),
            "task_id": task_id,
            "user_id": user_id,
            "kind": kind,
            "name": name,
            "store": store,
            "url": url,
            "product_key": product_key,
            "product_url": product_url,
            "why": why,
            "found_at": now_iso(),
            "promoted": existing["promoted"] if existing else False,
        },
        upsert=True,
    )
    return public(_discoveries().find_one(key)) or {}


def save_offer(
    user_id: str,
    product_key: str,
    store: str,
    price: float,
    url: str,
    shipping: float = 0,
    total: float | None = None,
    product_url: str = "",
) -> dict:
    """Insert today's price, or replace the same user + product + store.

    A second check updates price, shipping, total, and url. The id stays.
    """
    user_id = user_id or ""
    key = {"user_id": user_id, "product_key": product_key, "store": store}
    existing = _offers().find_one(key)
    _offers().replace_one(
        key,
        {
            "id": existing["id"] if existing else next_id(OFFERS),
            "user_id": user_id,
            "product_key": product_key,
            "product_url": product_url,
            "store": store,
            "price": price,
            "shipping": shipping,
            "total": price + shipping if total is None else total,
            "url": url,
            "checked_at": now_iso(),
        },
        upsert=True,
    )
    return public(_offers().find_one(key)) or {}


def list_unpromoted_discoveries(limit: int = 50) -> list[dict]:
    """Finds the agent is sure about, that are not in the catalog yet.

    An empty product_key means brand, name, or size is still uncertain, so
    those rows stay out of this list.
    """
    rows = (
        _discoveries()
        .find({"promoted": False, "product_key": {"$gt": ""}})
        .sort("found_at", 1)
        .limit(limit)
    )
    return [public(row) or {} for row in rows]





