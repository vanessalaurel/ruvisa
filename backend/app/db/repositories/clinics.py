"""HK clinics, treatment types, offerings, and review scores."""

from backend.app.db.client import get_database, next_id, now_iso, public
from backend.app.db.schema import (
    CLINIC_OFFERINGS,
    CLINIC_REVIEW_SCORES,
    CLINICS,
    TREATMENTS,
    USER_TREATMENT_PREFS,
)


def _db():
    return get_database()


def upsert_clinic(doc: dict) -> None:
    cid = doc["id"]
    existing = _db()[CLINICS].find_one({"id": cid})
    row = {
        "id": cid,
        "name_en": doc.get("name_en", ""),
        "name_zh": doc.get("name_zh", ""),
        "district": doc.get("district", ""),
        "address": doc.get("address", ""),
        "website": doc.get("website", ""),
        "price_tier": int(doc.get("price_tier") or 2),
        "created_at": existing.get("created_at") if existing else now_iso(),
    }
    _db()[CLINICS].replace_one({"id": cid}, row, upsert=True)


def upsert_treatment(doc: dict) -> None:
    key = doc["treatment_key"]
    existing = _db()[TREATMENTS].find_one({"treatment_key": key})
    row = {
        "id": key,
        "treatment_key": key,
        "name_en": doc.get("name_en", key.replace("_", " ").title()),
        "name_zh": doc.get("name_zh", ""),
        "concern_tags": doc.get("concern_tags") or [],
        "budget_band_hkd": doc.get("budget_band_hkd") or {"min": 0, "max": 999999},
        "typical_sessions": doc.get("typical_sessions", ""),
        "downtime_days": doc.get("downtime_days", 0),
    }
    if not existing:
        row["concern_tags"] = row["concern_tags"] or _default_concern_tags(key)
        row["budget_band_hkd"] = _default_budget_band(key)
    _db()[TREATMENTS].replace_one({"treatment_key": key}, row, upsert=True)


def upsert_offering(doc: dict) -> None:
    clinic_id = doc["clinic_id"]
    treatment_key = doc["treatment_key"]
    key = {"clinic_id": clinic_id, "treatment_key": treatment_key}
    existing = _db()[CLINIC_OFFERINGS].find_one(key)
    row = {
        "id": existing["id"] if existing else next_id(CLINIC_OFFERINGS),
        "clinic_id": clinic_id,
        "treatment_key": treatment_key,
        "price_from_hkd": float(doc.get("price_from_hkd") or 0),
        "price_to_hkd": float(doc.get("price_to_hkd") or doc.get("price_from_hkd") or 0),
        "expertise_score": float(doc.get("expertise_score") or 0.5),
        "evidence_notes": doc.get("evidence_notes", ""),
        "source_url": doc.get("source_url", ""),
        "last_checked_at": now_iso(),
    }
    _db()[CLINIC_OFFERINGS].replace_one(key, row, upsert=True)


def upsert_review_score(doc: dict) -> None:
    clinic_id = doc["clinic_id"]
    treatment_key = doc["treatment_key"]
    key = {"clinic_id": clinic_id, "treatment_key": treatment_key}
    existing = _db()[CLINIC_REVIEW_SCORES].find_one(key)
    sources = doc.get("review_sources") or doc.get("sources") or []
    if isinstance(sources, str):
        sources = [s.strip() for s in sources.split("|") if s.strip()]
    row = {
        "id": existing.get("id") if existing else next_id(CLINIC_REVIEW_SCORES),
        "clinic_id": clinic_id,
        "treatment_key": treatment_key,
        "score_0_100": float(doc.get("review_score") or doc.get("score_0_100") or 0),
        "confidence": float(doc.get("confidence") or 0.5),
        "top_quote_en": doc.get("review_quote_en") or doc.get("top_quote_en") or "",
        "top_quote_zh": doc.get("top_quote_zh") or "",
        "sources": sources,
        "scored_at": now_iso(),
    }
    _db()[CLINIC_REVIEW_SCORES].replace_one(key, row, upsert=True)


def list_clinics() -> list[dict]:
    return [public(r) for r in _db()[CLINICS].find({})]


def list_treatments() -> list[dict]:
    return [public(r) for r in _db()[TREATMENTS].find({})]


def list_offerings() -> list[dict]:
    return [public(r) for r in _db()[CLINIC_OFFERINGS].find({})]


def list_review_scores() -> list[dict]:
    return [public(r) for r in _db()[CLINIC_REVIEW_SCORES].find({})]


def get_user_treatment_prefs(user_id: str) -> dict | None:
    return public(_db()[USER_TREATMENT_PREFS].find_one({"user_id": user_id}))


def set_user_treatment_prefs(
    user_id: str,
    budget_hkd: float | None = None,
    districts: list[str] | None = None,
    avoid_invasive: bool | None = None,
) -> dict:
    existing = _db()[USER_TREATMENT_PREFS].find_one({"user_id": user_id}) or {}
    row = {
        "user_id": user_id,
        "budget_hkd": budget_hkd if budget_hkd is not None else existing.get("budget_hkd", 8000),
        "districts": districts if districts is not None else existing.get("districts", []),
        "avoid_invasive": avoid_invasive if avoid_invasive is not None else existing.get("avoid_invasive", False),
        "updated_at": now_iso(),
    }
    _db()[USER_TREATMENT_PREFS].replace_one({"user_id": user_id}, row, upsert=True)
    return public(row) or {}


_TREATMENT_META = {
    "chemical_peel_acne": {"name_en": "Chemical peel (acne)", "name_zh": "化学换肤（暗疮）", "concerns": ["acne", "comedonal_acne"], "budget": [600, 3500]},
    "laser_pigmentation": {"name_en": "Laser for pigmentation", "name_zh": "激光去斑", "concerns": ["pigmentation", "acne_scars_texture"], "budget": [1200, 8000]},
    "microneedling_texture": {"name_en": "Microneedling / RF", "name_zh": "微针／射频", "concerns": ["acne_scars_texture", "pores"], "budget": [1200, 5000]},
    "hifu_lifting": {"name_en": "HIFU lifting", "name_zh": "超声刀紧致", "concerns": ["wrinkles", "pores"], "budget": [5000, 20000]},
    "botox_wrinkles": {"name_en": "Botox (wrinkles)", "name_zh": "肉毒去皱", "concerns": ["wrinkles"], "budget": [2000, 6000]},
    "ipl_redness": {"name_en": "IPL for redness", "name_zh": "光子嫩肤（泛红）", "concerns": ["redness"], "budget": [500, 2500]},
    "hydrafacial_glow": {"name_en": "Hydrafacial", "name_zh": "水漾焕肤", "concerns": ["pores", "comedonal_acne"], "budget": [600, 2000]},
}


def _default_concern_tags(treatment_key: str) -> list[str]:
    return _TREATMENT_META.get(treatment_key, {}).get("concerns", [])


def _default_budget_band(treatment_key: str) -> dict:
    b = _TREATMENT_META.get(treatment_key, {}).get("budget", [0, 50000])
    return {"min": b[0], "max": b[1]}