"""Rank HK in-clinic treatments and best clinic per treatment from scan + budget."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.db.repositories import clinics as clinic_repo

CONCERNS = [
    "acne", "comedonal_acne", "pigmentation",
    "acne_scars_texture", "pores", "redness", "wrinkles",
]

RULES_PATH = Path(__file__).resolve().parents[3] / "data" / "treatment_concern_rules.json"


def _load_rules() -> list[dict]:
    if not RULES_PATH.is_file():
        return []
    data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    return data.get("rules") or []


def _concern_map(concern_vector: list[float] | None) -> dict[str, float]:
    if not concern_vector or len(concern_vector) != len(CONCERNS):
        return {c: 0.0 for c in CONCERNS}
    return {c: float(v) for c, v in zip(CONCERNS, concern_vector)}


def _rank_treatment_keys(concern_vector: list[float] | None, top_n: int = 4) -> list[tuple[str, float]]:
    cmap = _concern_map(concern_vector)
    scores: dict[str, float] = {}
    for rule in _load_rules():
        key = rule.get("treatment_key")
        concern = rule.get("concern")
        weight = float(rule.get("weight") or 0)
        if not key or concern not in cmap:
            continue
        scores[key] = scores.get(key, 0.0) + weight * cmap[concern]
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    if not ranked:
        ranked = [("hydrafacial_glow", 0.1), ("chemical_peel_acne", 0.1)]
    return ranked[:top_n]


def build_treatment_recommendations(
    concern_vector: list[float] | None,
    budget_hkd: float = 8000,
    districts: list[str] | None = None,
    top_treatments: int = 4,
    clinics_per_treatment: int = 2,
) -> dict:
    treatments_by_key = {t["treatment_key"]: t for t in clinic_repo.list_treatments()}
    clinics_by_id = {c["id"]: c for c in clinic_repo.list_clinics()}
    offerings = clinic_repo.list_offerings()
    reviews = {
        (r["clinic_id"], r["treatment_key"]): r for r in clinic_repo.list_review_scores()
    }

    district_filter = {d.lower() for d in (districts or []) if d}
    budget = float(budget_hkd or 8000)

    items = []
    for treatment_key, match_score in _rank_treatment_keys(concern_vector, top_n=top_treatments):
        tmeta = treatments_by_key.get(treatment_key) or {"treatment_key": treatment_key, "name_en": treatment_key}
        band = tmeta.get("budget_band_hkd") or {"min": 0, "max": budget}
        if float(band.get("min", 0)) > budget:
            continue

        candidates = []
        for off in offerings:
            if off["treatment_key"] != treatment_key:
                continue
            if off.get("price_from_hkd", 0) > budget:
                continue
            clinic = clinics_by_id.get(off["clinic_id"])
            if not clinic:
                continue
            if district_filter and (clinic.get("district") or "").lower() not in district_filter:
                continue
            rev = reviews.get((off["clinic_id"], treatment_key), {})
            review_score = float(rev.get("score_0_100") or 0) / 100.0
            rank = (
                0.55 * float(off.get("expertise_score") or 0)
                + 0.35 * review_score
                + 0.10 * min(1.0, match_score)
            )
            candidates.append({
                "clinic_id": clinic["id"],
                "clinic_name_en": clinic.get("name_en"),
                "clinic_name_zh": clinic.get("name_zh"),
                "district": clinic.get("district"),
                "website": clinic.get("website"),
                "price_from_hkd": off.get("price_from_hkd"),
                "price_to_hkd": off.get("price_to_hkd"),
                "expertise_score": off.get("expertise_score"),
                "why": off.get("evidence_notes"),
                "source_url": off.get("source_url"),
                "review_score": rev.get("score_0_100"),
                "review_quote": rev.get("top_quote_en"),
                "review_sources": rev.get("sources") or [],
                "rank_score": round(rank, 4),
            })
        candidates.sort(key=lambda x: -x["rank_score"])
        if not candidates:
            continue
        items.append({
            "treatment_key": treatment_key,
            "name_en": tmeta.get("name_en"),
            "name_zh": tmeta.get("name_zh"),
            "match_score": round(match_score, 4),
            "clinics": candidates[:clinics_per_treatment],
        })

    return {
        "budget_hkd": budget,
        "districts": list(districts or []),
        "treatments": items,
        "disclaimer": "Informational only — not medical advice. Confirm with a licensed provider.",
    }