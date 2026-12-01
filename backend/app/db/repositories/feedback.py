"""MVP questionnaire answers. Scores are integers from 1 to 5."""

from backend.app.db.client import get_database, next_id, now_iso, public
from backend.app.db.schema import USER_FEEDBACK


def _col():
    return get_database()[USER_FEEDBACK]


def create_user_feedback(
    user_id: str,
    compare_ecommerce: int,
    recommendation_helpfulness: int,
    trust_evidence: int,
    ease_of_use: int,
    would_use_again: int,
    open_comment: str | None = None,
) -> dict:
    scores = [compare_ecommerce, recommendation_helpfulness, trust_evidence, ease_of_use, would_use_again]
    if any(not isinstance(s, int) or s < 1 or s > 5 for s in scores):
        raise ValueError("All feedback scores must be integers from 1 to 5")
    doc = {
        "id": next_id(USER_FEEDBACK),
        "user_id": user_id,
        "compare_ecommerce": compare_ecommerce,
        "recommendation_helpfulness": recommendation_helpfulness,
        "trust_evidence": trust_evidence,
        "ease_of_use": ease_of_use,
        "would_use_again": would_use_again,
        "open_comment": (open_comment or "").strip() or None,
        "created_at": now_iso(),
    }
    _col().insert_one(doc)
    return public(doc)


def get_user_feedback(user_id: str, limit: int = 10) -> list[dict]:
    rows = _col().find({"user_id": user_id}).sort("created_at", -1).limit(limit)
    return [public(r) for r in rows]


def get_latest_user_feedback(user_id: str) -> dict | None:
    items = get_user_feedback(user_id, limit=1)
    return items[0] if items else None
