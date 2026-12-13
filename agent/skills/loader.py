"""Load agent skills and pick which apply to each user message."""

from __future__ import annotations

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent

# Short names must match a folder under agent/skills/<name>/SKILL.md
SKILL_IDS = (
    "post-scan-journey",
    "routine-builder",
    "brand-concierge",
    "product-versus",
    "trends-discovery",
    "catalog-shopper",
)


def select_skills(message: str) -> list[str]:
    """Keyword router — attach 0–2 skills per turn (plus core prompt always)."""
    m = message.lower()
    picked: list[str] = []

    def add(skill_id: str) -> None:
        if skill_id in SKILL_IDS and skill_id not in picked:
            picked.append(skill_id)

    # Post-scan / journey (highest priority workflow)
    if any(
        w in m
        for w in (
            "new scan",
            "just scanned",
            "after my scan",
            "skin journey",
            "skin progress",
            "last scan",
            "compare scan",
            "skin changed",
            "did my skin",
            "get better",
            "get worse",
            "improved",
            "worsened",
        )
    ):
        add("post-scan-journey")

    # Full routine
    if any(w in m for w in ("full routine", "complete routine", "5 step", "morning routine", "night routine", "routine together")):
        add("routine-builder")

    # Brand lock-in
    brand_hits = re.findall(
        r"\b(anua|cerave|cosrx|laneige|innisfree|kiehl|the ordinary|ordinary|la roche|laroche)\b",
        m,
        re.I,
    )
    if brand_hits or re.search(r"\b(best|recommend).{0,40}\bbrand\b", m):
        add("brand-concierge")

    # Vs compare
    if " vs " in m or " versus " in m or re.search(r"\bwhich (one|should i get)\b", m):
        add("product-versus")

    # Trends / viral (not personalized catalog-only)
    if any(w in m for w in ("trending", "viral", "popular right now", "tiktok", "what's hot", "whats hot", "k-beauty trend")):
        add("trends-discovery")

    # Catalog search / budget
    if any(w in m for w in ("under $", "cheap", "budget", "alternatives", "something else", "search for", "find products")):
        add("catalog-shopper")

    # Default: light catalog guidance when asking for recs without another skill
    if not picked and any(w in m for w in ("recommend", "products for", "help my", "what should i buy")):
        add("catalog-shopper")

    return picked[:2]


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            return text[end + 3 :].lstrip()
    return text


def load_skill_body(skill_id: str) -> str | None:
    path = SKILLS_DIR / skill_id / "SKILL.md"
    if not path.is_file():
        return None
    return _strip_frontmatter(path.read_text(encoding="utf-8")).strip()


def load_skills_text(skill_ids: list[str]) -> str:
    blocks = []
    for sid in skill_ids:
        body = load_skill_body(sid)
        if body:
            blocks.append(f"## Active skill: {sid}\n\n{body}")
    if not blocks:
        return ""
    return "\n\n---\n\n".join(blocks)