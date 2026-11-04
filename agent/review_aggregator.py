"""Cross-source review intelligence: Sephora (catalog) + Reddit + web/forums -> one verdict.

Every text, whatever its source, is graded by the same rule-based analyzer used for the
catalog (labeling/label_reviews.py): per-concern effectiveness, per-skin-type suitability,
and general sentiment. Each item is then weighted by source trust and engagement (upvotes):
anonymous community sources (Reddit, beauty forums) rank highest, Sephora's verified ratings
next, search snippets lowest. A separate ingredient-safety layer (INCIDecoder comedogenic /
irritancy ratings) flags breakout and irritation risk independently of opinions.
"""

import logging
import math
import re
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from langchain_core.tools import tool

from labeling.label_reviews import CONCERNS, SKIN_TYPES, check_general_sentiment, label_review

from . import research_tools as rt
from .tools import _load_product_data

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVIEW_FILES = [
    PROJECT_ROOT / "labeling" / "reviews_labeled.jsonl",
    PROJECT_ROOT / "data" / "raw" / "sephora" / "reviews" / "reviews.jsonl",
]

# Base trust per source; engagement multiplies this (see _engagement).
# Anonymous community sources rank highest (least incentive to flatter a retailer's listing);
# Sephora keeps a verified star rating but is a retail surface; snippets are weakest.
SOURCE_WEIGHT = {
    "reddit_comment": 1.0,
    "reddit_post": 0.95,
    "forum_page": 0.95,    # a review page from a known beauty forum
    "sephora": 0.7,        # verified star rating + text, but on a retail site
    "web_snippet": 0.4,    # search-result snippet only
}

# Ingredient-safety source. CosDNA and SkinSort sit behind a Cloudflare bot challenge that
# blocks server-side fetches; INCIDecoder publishes the same per-ingredient comedogenicity
# (0-5) and irritancy (0-5) scale plus its own rating, and is fetchable.
SAFETY_SEARCH_URL = "https://incidecoder.com/search"
SAFETY_BASE_URL = "https://incidecoder.com"
RISK_THRESHOLD = 3  # com./irr. value at or above which an ingredient is flagged
FORUM_DOMAINS = ("makeupalley.com", "influenster.com", "beautypedia.com", "temptalia.com",
                 "skincarisma.com", "incidecoder.com", "inkeedecoder.com", "beautytalk.com")
SKIP_DOMAINS = ("reddit.com", "sephora.", "amazon.", "youtube.com", "tiktok.com", "instagram.com")
PRIOR_WEIGHT = 2.0        # pseudo-evidence at neutral sentiment (see aggregate)
MIN_CONFIDENCE_TO_CALL = 0.3

_sephora_index: dict[str, list[dict]] | None = None


# ── Catalog + Sephora reviews ─────────────────────────────────────────────

def _path_key(url: str) -> str:
    p = urlparse(unquote(url or "").strip())
    return (p.path or "").rstrip("/").lower()


def _sephora_reviews_by_path() -> dict[str, list[dict]]:
    global _sephora_index
    if _sephora_index is not None:
        return _sephora_index
    import json

    index: dict[str, list[dict]] = {}
    for path in REVIEW_FILES:
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                index.setdefault(_path_key(d.get("product_url", "")), []).append(d)
        if index:
            break
    _sephora_index = index
    return index


def find_catalog_product(name: str) -> tuple[Optional[str], Optional[dict]]:
    """Best catalog match for a free-text product name (all query words must appear)."""
    products, _ = _load_product_data()
    words = [w for w in re.findall(r"[a-z0-9%+]+", name.lower()) if len(w) > 1]
    if not words:
        return None, None
    best, best_len = None, float("inf")
    for url, p in products.items():
        hay = f"{p.get('brand', '')} {p.get('title', '')} {p.get('full_name', '')}".lower()
        if all(w in hay for w in words) and len(hay) < best_len:
            best, best_len = (url, p), len(hay)
    return best if best else (None, None)


# ── Ingredient safety (INCIDecoder) ───────────────────────────────────────

def _query_words(name: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9%]+", name.lower()) if len(w) > 2]


def _risk(values: list[int]) -> float:
    """0..1 risk from flagged ingredient values: one 5/5 ≈ 0.5, two 3/5 ≈ 0.33."""
    return min(1.0, sum(v - (RISK_THRESHOLD - 1) for v in values if v >= RISK_THRESHOLD) / 6.0)


def fetch_ingredient_safety(product_name: str) -> Optional[dict]:
    """Per-ingredient comedogenic/irritancy ratings for a product, or None if not found."""
    import httpx
    from bs4 import BeautifulSoup

    headers = {"User-Agent": rt.USER_AGENT}
    r = httpx.get(SAFETY_SEARCH_URL, params={"query": product_name}, headers=headers,
                  timeout=rt.HTTP_TIMEOUT, follow_redirects=True)
    r.raise_for_status()
    words = _query_words(product_name)
    page_url = None
    for a in BeautifulSoup(r.text, "html.parser").select("a[href^='/products/']"):
        text = a.get_text(" ", strip=True).lower()
        href = a.get("href", "")
        if href.endswith("/create") or not text:
            continue
        hit = sum(1 for w in words if w in text)
        if words and hit >= max(1, round(0.6 * len(words))):
            page_url = SAFETY_BASE_URL + href
            break
    if not page_url:
        return None

    r = httpx.get(page_url, headers=headers, timeout=rt.HTTP_TIMEOUT, follow_redirects=True)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    table = soup.select_one("table")
    if not table:
        return None

    ingredients, comedogenic, irritant, icky, stars, fragrance, alcohol = [], [], [], [], [], [], []
    for tr in table.select("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(cells) < 4 or not cells[0]:
            continue
        name, functions, irr_com, rating = cells[0], cells[1].lower(), cells[2], cells[3].lower()
        ingredients.append(name)
        m = re.match(r"\s*(\d)\s*,\s*(\d)", irr_com)
        if m:
            irr, com = int(m.group(1)), int(m.group(2))
            if com >= RISK_THRESHOLD:
                comedogenic.append((name, com))
            if irr >= RISK_THRESHOLD:
                irritant.append((name, irr))
        if "icky" in rating:
            icky.append(name)
        elif "superstar" in rating or "goodie" in rating:
            stars.append(name)
        low = name.lower()
        if low in ("parfum", "fragrance", "parfum (fragrance)", "aroma") or functions.strip() in ("perfuming", "fragrance"):
            fragrance.append(name)
        if low.startswith("alcohol denat") or low in ("alcohol", "ethanol", "sd alcohol 40"):
            alcohol.append(name)

    if not ingredients:
        return None
    return {
        "source": "INCIDecoder",
        "url": page_url,
        "n_ingredients": len(ingredients),
        "comedogenic": comedogenic,          # [(ingredient, 0-5)]
        "irritant": irritant,                # [(ingredient, 0-5)]
        "icky": icky,
        "beneficial": stars[:8],
        "fragrance": fragrance,
        "drying_alcohol": alcohol,
        "breakout_risk": round(_risk([c for _, c in comedogenic]), 2),
        "irritation_risk": round(_risk([i for _, i in irritant]), 2),
    }


# ── Gathering ─────────────────────────────────────────────────────────────

def _mentions_product(text: str, name: str) -> bool:
    tokens = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if len(w) >= 4]
    low = text.lower()
    return any(t in low for t in tokens) if tokens else True


def gather_reviews(product_name: str, catalog_url: Optional[str] = None,
                   reddit_posts: int = 8, comments_per_post: int = 15, web_results: int = 8,
                   forum_pages: int = 2) -> list[dict]:
    """Collect review-like texts about a product from every source we have."""
    items: list[dict] = []

    if catalog_url:
        for r in _sephora_reviews_by_path().get(_path_key(catalog_url), []):
            text = f"{r.get('headline') or ''}. {r.get('review_text') or ''}".strip(". ")
            if text:
                items.append({"source": "sephora", "text": text, "rating": r.get("rating"),
                              "score": None, "url": catalog_url})

    try:
        posts = rt._reddit_search_posts(product_name, None, "relevance", "all", reddit_posts)
    except Exception as e:
        logger.warning("reddit gather failed: %s", e)
        posts = []
    api = rt._reddit_api_enabled()
    for p in posts:
        text = f"{p.get('title', '')}. {p.get('full_text') or p.get('text') or ''}".strip(". ")
        score = p.get("score") if isinstance(p.get("score"), int) else None
        if text and _mentions_product(text, product_name):
            items.append({"source": "reddit_post", "text": text, "rating": None,
                          "score": score, "url": p.get("url", "")})
    if api:
        top_posts = sorted((p for p in posts if p.get("id")),
                           key=lambda p: -(p.get("score") or 0))[:3]
        for p in top_posts:
            try:
                for c in rt._reddit_comments(p["id"], comments_per_post):
                    if _mentions_product(c["text"], product_name) or len(c["text"]) > 120:
                        items.append({"source": "reddit_comment", "text": c["text"],
                                      "rating": None, "score": c.get("score"), "url": c["url"]})
            except Exception as e:
                logger.warning("reddit comments failed: %s", e)

    try:
        results = rt._web_search_raw(f"{product_name} review", web_results)
    except Exception as e:
        logger.warning("web gather failed: %s", e)
        results = []
    pages_read = 0
    for r in results:
        url = r.get("url", "")
        host = urlparse(url).netloc.lower()
        if any(s in host for s in SKIP_DOMAINS):
            continue
        snippet = r.get("snippet") or ""
        if snippet:
            items.append({"source": "web_snippet", "text": f"{r.get('title', '')}. {snippet}",
                          "rating": None, "score": None, "url": url})
        if pages_read < forum_pages and any(d in host for d in FORUM_DOMAINS) and rt._is_public_url(url):
            try:
                _, text = rt._fetch_page_text(url, 6000)
                if len(text) > 300:
                    items.append({"source": "forum_page", "text": text, "rating": None,
                                  "score": None, "url": url})
                    pages_read += 1
            except Exception as e:
                logger.warning("forum page read failed %s: %s", url, e)
    return items


# ── Scoring ───────────────────────────────────────────────────────────────

def _engagement(score) -> float:
    if not isinstance(score, int) or score <= 0:
        return 1.0
    return min(2.5, 1.0 + math.log1p(score) / 3.0)


def analyze_item(item: dict) -> dict:
    """Grade one text with the catalog review analyzer and attach a weighted sentiment."""
    text = item["text"]
    rating = item.get("rating")
    rating_i = int(rating) if isinstance(rating, (int, float)) else 3
    concern_labels, skin_labels = label_review({"review_text": text, "headline": "", "rating": rating_i})
    gp, gn = check_general_sentiment(text)
    pos = gp + sum(1 for v in concern_labels.values() if v == 1) + sum(1 for v in skin_labels.values() if v == 1)
    neg = gn + sum(1 for v in concern_labels.values() if v == -1) + sum(1 for v in skin_labels.values() if v == -1)

    pattern = (pos - neg) / (pos + neg) if pos + neg else None
    rating_s = (float(rating) - 3) / 2 if isinstance(rating, (int, float)) else None
    if rating_s is not None and pattern is not None:
        sentiment = 0.6 * rating_s + 0.4 * pattern
    else:
        sentiment = rating_s if rating_s is not None else pattern

    return {
        **item,
        "sentiment": sentiment,
        "weight": SOURCE_WEIGHT.get(item["source"], 0.5) * _engagement(item.get("score")),
        "concern_labels": concern_labels,
        "skin_labels": skin_labels,
    }


def aggregate(items: list[dict]) -> dict:
    graded = [analyze_item(i) for i in items]
    informative = [g for g in graded if g["sentiment"] is not None]
    wsum = sum(g["weight"] for g in informative)
    # Shrink toward neutral with a prior worth PRIOR_WEIGHT items, so one loud review can't
    # swing a product to ±1.0; the prior fades as real evidence accumulates.
    sentiment = (sum(g["sentiment"] * g["weight"] for g in informative) / (wsum + PRIOR_WEIGHT)
                 if wsum else None)

    by_source: dict[str, int] = {}
    for g in graded:
        by_source[g["source"]] = by_source.get(g["source"], 0) + 1

    def _axis(key: str, names: list[str]) -> dict:
        out = {}
        for n in names:
            p = sum(g["weight"] for g in graded if g[key].get(n) == 1)
            q = sum(g["weight"] for g in graded if g[key].get(n) == -1)
            mentions = sum(1 for g in graded if g[key].get(n) != 0)
            out[n] = {"score": round((p - q) / (p + q), 2) if p + q else None, "mentions": mentions}
        return out

    def _quotes(sign: int, k: int = 2) -> list[dict]:
        pool = [g for g in informative if sign * g["sentiment"] > 0.3 and g["source"] != "forum_page"]
        pool.sort(key=lambda g: -(g["weight"] * abs(g["sentiment"])))
        return [{"source": g["source"], "url": g["url"], "text": g["text"][:220]} for g in pool[:k]]

    return {
        "n_items": len(graded),
        "n_informative": len(informative),
        "by_source": by_source,
        "sentiment": round(sentiment, 3) if sentiment is not None else None,
        "score_100": round(50 + 50 * sentiment) if sentiment is not None else None,
        "confidence": round(1 - math.exp(-len(informative) / 8), 2),
        "concerns": _axis("concern_labels", CONCERNS),
        "skin_types": _axis("skin_labels", SKIN_TYPES),
        "positive_quotes": _quotes(+1),
        "negative_quotes": _quotes(-1),
    }


def product_verdict(product_name: str) -> dict:
    """Gather + aggregate for one product, with catalog context when available. Cached."""
    def _run() -> dict:
        url, p = find_catalog_product(product_name)
        agg = aggregate(gather_reviews(product_name, url))
        agg["product"] = product_name
        agg["in_catalog"] = bool(url)
        try:
            agg["ingredient_safety"] = fetch_ingredient_safety(product_name)
        except Exception as e:
            logger.warning("ingredient safety lookup failed: %s", e)
            agg["ingredient_safety"] = None
        if p:
            ev = p.get("evidence_scores", {})
            agg["catalog"] = {
                "name": f"{p.get('brand', '')} - {p.get('title', '')}".strip(" -"),
                "price": p.get("price"), "rating": p.get("rating"),
                "review_count": p.get("review_count"), "url": url,
                "evidence_scores": {c: round(ev.get(c, 0), 3) for c in CONCERNS if ev.get(c, 0) > 0},
                "key_ingredients": (p.get("evidence_matched_ingredients") or [])[:6],
            }
        return agg

    return rt._cached(("verdict", product_name.lower().strip()), _run)


# ── Formatting ────────────────────────────────────────────────────────────

def _fmt_verdict(v: dict, concern: Optional[str], skin_type: Optional[str]) -> str:
    lines = [f"## {v.get('catalog', {}).get('name') or v['product']}"]
    if v.get("catalog"):
        c = v["catalog"]
        lines.append(f"Catalog: {c['price']} | Sephora rating {c['rating']} ({c['review_count']} reviews) | "
                     f"ingredient evidence: {c['evidence_scores'] or 'none'} | key actives: "
                     f"{', '.join(c['key_ingredients']) or 'n/a'}")
    else:
        lines.append("Not in the Ruvisa catalog (cannot be recommended for purchase here).")
    src = ", ".join(f"{k}={n}" for k, n in v["by_source"].items()) or "none"
    if v["score_100"] is None:
        lines.append(f"Cross-source review score: insufficient data (sources: {src})")
    else:
        lines.append(f"Cross-source review score: {v['score_100']}/100 "
                     f"(weighted sentiment {v['sentiment']:+.2f}, confidence {v['confidence']}, "
                     f"{v['n_informative']}/{v['n_items']} informative items; sources: {src})")
    axes = [(k, d) for k, d in v["concerns"].items() if d["mentions"]]
    if axes:
        lines.append("Concern effectiveness (−1..+1, mentions): " + ", ".join(
            f"{k} {d['score']:+.2f} ({d['mentions']})" + (" ◀ asked" if k == concern else "")
            for k, d in axes))
    skins = [(k, d) for k, d in v["skin_types"].items() if d["mentions"]]
    if skins:
        lines.append("Skin-type suitability: " + ", ".join(
            f"{k} {d['score']:+.2f} ({d['mentions']})" + (" ◀ user" if k == skin_type else "")
            for k, d in skins))
    for label, quotes in (("Positive", v["positive_quotes"]), ("Negative", v["negative_quotes"])):
        for q in quotes:
            lines.append(f"{label} [{q['source']}]: \"{q['text']}\" {q['url']}")
    lines.append(_fmt_safety(v.get("ingredient_safety")))
    return "\n".join(lines)


def _fmt_safety(s: Optional[dict]) -> str:
    if not s:
        return "Ingredient safety: no ingredient-rating page found."
    parts = [f"Ingredient safety ({s['source']}, {s['n_ingredients']} ingredients): "
             f"breakout risk {s['breakout_risk']}, irritation risk {s['irritation_risk']}"]
    if s["comedogenic"]:
        parts.append("  Comedogenic (≥3/5): " + ", ".join(f"{n} ({c}/5)" for n, c in s["comedogenic"]))
    if s["irritant"]:
        parts.append("  Irritant (≥3/5): " + ", ".join(f"{n} ({i}/5)" for n, i in s["irritant"]))
    if s["icky"]:
        parts.append("  Flagged 'icky': " + ", ".join(s["icky"]))
    if s["fragrance"]:
        parts.append("  Fragrance: " + ", ".join(s["fragrance"]))
    if s["drying_alcohol"]:
        parts.append("  Drying alcohol: " + ", ".join(s["drying_alcohol"]))
    if not (s["comedogenic"] or s["irritant"] or s["icky"] or s["fragrance"] or s["drying_alcohol"]):
        parts.append("  No comedogenic, irritant, fragrance, or drying-alcohol flags.")
    if s["beneficial"]:
        parts.append("  Beneficial actives: " + ", ".join(s["beneficial"]))
    parts.append(f"  {s['url']}")
    return "\n".join(parts)


def _axis_score(v: dict, axis: str, key: Optional[str]) -> Optional[float]:
    if not key:
        return None
    d = v.get(axis, {}).get(key)
    return d["score"] if d and d["mentions"] >= 2 else None


def _decision_score(v: dict, concern: Optional[str], skin_type: Optional[str]) -> Optional[float]:
    """Blend overall sentiment with the concern/skin-type axes the user cares about, and
    penalise ingredient risks that matter for that user (breakout risk for acne-prone/oily,
    irritation risk for sensitive/redness)."""
    parts = [(v["sentiment"], 1.0)] if v["sentiment"] is not None else []
    for val, w in ((_axis_score(v, "concerns", concern), 1.0),
                   (_axis_score(v, "skin_types", skin_type), 0.6),
                   ((v.get("catalog", {}).get("evidence_scores", {}).get(concern) if concern else None), 0.8)):
        if val is not None:
            parts.append((val, w))
    safety = v.get("ingredient_safety")
    if safety:
        if concern in ("acne", "comedonal_acne", "pores") or skin_type == "oily":
            parts.append((-safety["breakout_risk"], 0.8))
        if concern == "redness" or skin_type == "sensitive":
            parts.append((-safety["irritation_risk"], 0.8))
    if not parts:
        return None
    return sum(a * w for a, w in parts) / sum(w for _, w in parts)


# ── Tools ─────────────────────────────────────────────────────────────────

@tool
def analyze_product_reviews(product_name: str, concern: Optional[str] = None,
                            skin_type: Optional[str] = None) -> str:
    """Deep review analysis of ONE product across Sephora reviews, Reddit posts/comments, and
    beauty forums/web, graded with Ruvisa's review analyzer into a 0-100 score, per-concern
    effectiveness, skin-type suitability, and representative quotes. Works for products
    outside the catalog too. concern: acne, comedonal_acne, pigmentation, acne_scars_texture,
    pores, redness, wrinkles. skin_type: dry, oily, sensitive, normal, combination."""
    try:
        v = product_verdict(product_name)
    except Exception as e:
        logger.exception("analyze_product_reviews failed")
        return f"Review analysis failed for '{product_name}': {e}"
    return _fmt_verdict(v, concern, skin_type) + (
        "\n\nNote: Reddit/web items are anecdotal; Sephora items carry verified star ratings.")


@tool
def compare_products(product_a: str, product_b: str, concern: Optional[str] = None,
                     skin_type: Optional[str] = None) -> str:
    """Compare TWO products head-to-head using reviews gathered from Sephora, Reddit, and
    beauty forums, all graded by the same analyzer, plus catalog ingredient evidence when
    available. Returns per-product breakdowns and a data-driven verdict. Pass the user's
    concern (e.g. 'acne') and skin_type (e.g. 'oily') so the verdict is weighted for them."""
    try:
        va, vb = product_verdict(product_a), product_verdict(product_b)
    except Exception as e:
        logger.exception("compare_products failed")
        return f"Comparison failed: {e}"

    sa, sb = _decision_score(va, concern, skin_type), _decision_score(vb, concern, skin_type)
    na = va.get("catalog", {}).get("name") or product_a
    nb = vb.get("catalog", {}).get("name") or product_b
    out = [_fmt_verdict(va, concern, skin_type), "", _fmt_verdict(vb, concern, skin_type), "", "## Verdict"]
    focus = " for " + ", ".join(x for x in (concern, f"{skin_type} skin" if skin_type else None) if x) if (concern or skin_type) else ""
    lo = min(va["confidence"], vb["confidence"])
    if sa is None or sb is None or lo < MIN_CONFIDENCE_TO_CALL:
        shown = " / ".join(f"{n} {s:+.2f}" for n, s in ((na, sa), (nb, sb)) if s is not None)
        out.append(f"Not enough review data to call a winner (confidence {lo}; provisional scores: "
                   f"{shown or 'none'}). Explain what IS known, say the evidence is thin, and use "
                   "catalog ingredient evidence or price as the tiebreaker.")
    else:
        diff = sa - sb
        if abs(diff) < 0.08:
            out.append(f"Too close to call{focus}: {na} {sa:+.2f} vs {nb} {sb:+.2f}. "
                       "Decide on price, texture preference, or ingredient conflicts with the user's routine.")
        else:
            w, l, ws, ls = (na, nb, sa, sb) if diff > 0 else (nb, na, sb, sa)
            out.append(f"{w} leads{focus}: decision score {ws:+.2f} vs {ls:+.2f} "
                       f"(blend of weighted review sentiment, concern effectiveness, skin-type fit, "
                       f"and catalog ingredient evidence).")
        if lo < 0.5:
            out.append(f"Low confidence ({lo}): few informative reviews for at least one product — say so.")
    out.append("Cite the quote URLs above; label Reddit/web findings as anecdotal.")
    return "\n".join(out)


@tool
def check_ingredient_safety(product_name: str) -> str:
    """Scientific ingredient check for a product: per-ingredient comedogenic (breakout) and
    irritancy ratings on the 0-5 scale, fragrance and drying alcohol, flagged and beneficial
    ingredients, plus overall breakout_risk and irritation_risk (0-1). Use for "will X break
    me out?", "is X safe for sensitive skin?", "does X have fragrance?". Works for any product."""
    try:
        s = rt._cached(("safety", product_name.lower().strip()),
                       lambda: fetch_ingredient_safety(product_name))
    except Exception as e:
        logger.exception("check_ingredient_safety failed")
        return f"Ingredient safety lookup failed for '{product_name}': {e}"
    if not s:
        return (f"No ingredient-rating page found for '{product_name}'. Try the exact brand + product "
                "name, or ask the user for the ingredient list.")
    return f"## {product_name}\n" + _fmt_safety(s) + (
        "\n\nComedogenicity ratings are from rabbit-ear/human patch literature and are per-ingredient; "
        "formulation and concentration matter, so treat them as risk signals, not guarantees.")


AGGREGATOR_TOOLS = [analyze_product_reviews, compare_products, check_ingredient_safety]
