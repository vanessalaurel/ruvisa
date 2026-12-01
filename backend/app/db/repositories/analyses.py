"""Face scans and the skin-improvement math that compares the last two scans."""

import json

from backend.app.db.client import get_database, next_id, now_iso, public
from backend.app.db.schema import ANALYSES, PURCHASES, RECOMMENDATIONS

CONCERNS = [
    "acne", "comedonal_acne", "pigmentation",
    "acne_scars_texture", "pores", "redness", "wrinkles",
]


def _col():
    return get_database()[ANALYSES]


def save_analysis(
    user_id: str,
    image_path: str | None = None,
    concern_vector: list[float] | None = None,
    acne_summary: dict | None = None,
    wrinkle_summary: dict | None = None,
    full_report: dict | None = None,
) -> int:
    analysis_id = next_id(ANALYSES)
    _col().insert_one({
        "id": analysis_id,
        "user_id": user_id,
        "image_path": image_path,
        "concern_vector": concern_vector,
        "acne_summary": acne_summary,
        "wrinkle_summary": wrinkle_summary,
        "full_report": full_report,
        "created_at": now_iso(),
    })
    return analysis_id


def get_analysis_history(user_id: str, limit: int = 10) -> list[dict]:
    rows = _col().find({"user_id": user_id}).sort([("created_at", -1), ("id", -1)]).limit(limit)
    return [public(r) for r in rows]


def compute_skin_improvement(user_id: str) -> dict | None:
    """Positive improvement_pct means the newer scan has lower concern scores."""
    analyses = get_analysis_history(user_id, limit=2)
    if len(analyses) < 2:
        return None
    latest, previous = analyses[0], analyses[1]
    cv_latest = _as_list(latest.get("concern_vector"))
    cv_prev = _as_list(previous.get("concern_vector"))
    if len(cv_latest) != 7 or len(cv_prev) != 7:
        return None

    avg_old = sum(cv_prev) / 7
    avg_new = sum(cv_latest) / 7
    improvement_pct = 0.0 if avg_old < 0.01 else ((avg_old - avg_new) / avg_old) * 100
    return {
        "improvement_pct": round(improvement_pct, 1),
        "latest_date": latest.get("created_at"),
        "previous_date": previous.get("created_at"),
        "latest_score": round(100 - avg_new * 80, 0),
        "previous_score": round(100 - avg_old * 80, 0),
        "concern_changes": {c: round(cv_latest[i] - cv_prev[i], 3) for i, c in enumerate(CONCERNS)},
    }


def products_used_since(user_id: str, since: str) -> set[str]:
    """Product URLs recommended or purchased on/after a timestamp. Used when scoring outcomes."""
    db = get_database()
    recs = db[RECOMMENDATIONS].find({"user_id": user_id, "created_at": {"$gte": since}}, {"product_url": 1})
    buys = db[PURCHASES].find({"user_id": user_id, "purchased_at": {"$gte": since}}, {"product_url": 1})
    urls = {r.get("product_url") for r in recs} | {p.get("product_url") for p in buys}
    urls.discard(None)
    urls.discard("")
    return urls


def _as_list(value) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value) if value else []
        except (json.JSONDecodeError, TypeError):
            return []
    return value if isinstance(value, list) else []
