"""Open-web research tools: web search, Reddit, social trends, and page reading.

Works with no keys (keyless metasearch; Reddit results via web search). Optional keys:
  TAVILY_API_KEY or BRAVE_API_KEY            -> reliable web search
  REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET    -> official Reddit API (upvotes, real "top this week")
"""

import ipaddress
import logging
import os
import socket
import time
from typing import Optional
from urllib.parse import urlparse

import httpx
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

USER_AGENT = os.environ.get(
    "RUVISA_USER_AGENT", "Ruvisa/1.0 (skincare research assistant; +https://ruvisa.app)"
)
HTTP_TIMEOUT = 15.0
CACHE_TTL_SECONDS = int(os.environ.get("RUVISA_RESEARCH_CACHE_TTL", "1800"))

BEAUTY_SUBREDDITS = [
    "SkincareAddiction", "AsianBeauty", "30PlusSkinCare",
    "acne", "KoreanBeauty", "MakeupAddiction",
]

_cache: dict[tuple, tuple[float, str]] = {}
_reddit_token: dict = {"value": None, "expires": 0.0}


def _cached(key: tuple, fn):
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < CACHE_TTL_SECONDS:
        return hit[1]
    value = fn()
    _cache[key] = (now, value)
    return value


# ── Web search ────────────────────────────────────────────────────────────

def _search_tavily(query: str, max_results: int) -> list[dict]:
    r = httpx.post(
        "https://api.tavily.com/search",
        json={"api_key": os.environ["TAVILY_API_KEY"], "query": query, "max_results": max_results},
        timeout=HTTP_TIMEOUT,
    )
    r.raise_for_status()
    return [
        {"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")}
        for x in r.json().get("results", [])
    ]


def _search_brave(query: str, max_results: int) -> list[dict]:
    r = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": max_results},
        headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"], "Accept": "application/json"},
        timeout=HTTP_TIMEOUT,
    )
    r.raise_for_status()
    return [
        {"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("description", "")}
        for x in r.json().get("web", {}).get("results", [])
    ]


_AD_HOSTS = ("bing.com/aclick", "duckduckgo.com/y.js", "googleadservices.com")


def _search_ddg(query: str, max_results: int) -> list[dict]:
    """Keyless metasearch; individual backends are flaky, so try several until one answers."""
    from ddgs import DDGS

    for backend in ("auto", "bing", "google", "duckduckgo"):
        try:
            raw = DDGS().text(query, max_results=max_results, backend=backend)
        except Exception:
            continue
        results = [
            {"title": x.get("title", ""), "url": x.get("href", ""), "snippet": x.get("body", "")}
            for x in raw
            if not any(ad in x.get("href", "") for ad in _AD_HOSTS)
        ]
        if results:
            return results
    return []


def _web_search_raw(query: str, max_results: int) -> list[dict]:
    if os.environ.get("TAVILY_API_KEY"):
        return _search_tavily(query, max_results)
    if os.environ.get("BRAVE_API_KEY"):
        return _search_brave(query, max_results)
    return _search_ddg(query, max_results)


def _format_results(header: str, results: list[dict]) -> str:
    if not results:
        return f"{header}\nNo results found."
    lines = [header]
    for i, r in enumerate(results, 1):
        snippet = (r.get("snippet") or "").replace("\n", " ")[:300]
        lines.append(f"{i}. {r.get('title', '')}\n   {r.get('url', '')}\n   {snippet}")
    return "\n".join(lines)


@tool
def web_search(query: str, site: Optional[str] = None, max_results: int = 5) -> str:
    """Search the open web for current information not in the Ruvisa catalog: ingredient research,
    news, brand launches, prices on other shops, dermatologist articles, beauty forums.
    site: optionally restrict to one domain, e.g. 'incidecoder.com' or 'makeupalley.com'.
    Always cite the returned URLs in your answer."""
    max_results = max(1, min(int(max_results), 10))
    q = f"{query} site:{site}" if site else query
    try:
        results = _cached(("web", q, max_results), lambda: _web_search_raw(q, max_results))
    except Exception as e:
        logger.exception("web_search failed")
        return f"Web search failed: {e}"
    return _format_results(f"Web results for '{q}':", results)


# ── Reddit ────────────────────────────────────────────────────────────────

def _reddit_api_enabled() -> bool:
    return bool(os.environ.get("REDDIT_CLIENT_ID") and os.environ.get("REDDIT_CLIENT_SECRET"))


def _reddit_get(path: str, params: dict) -> dict:
    """GET a Reddit listing via the official OAuth API (Reddit blocks anonymous JSON requests)."""
    headers = {"User-Agent": USER_AGENT}
    if time.time() >= _reddit_token["expires"]:
        tr = httpx.post(
            "https://www.reddit.com/api/v1/access_token",
            data={"grant_type": "client_credentials"},
            auth=(os.environ["REDDIT_CLIENT_ID"], os.environ["REDDIT_CLIENT_SECRET"]),
            headers=headers,
            timeout=HTTP_TIMEOUT,
        )
        tr.raise_for_status()
        tok = tr.json()
        _reddit_token["value"] = tok["access_token"]
        _reddit_token["expires"] = time.time() + tok.get("expires_in", 3600) - 60
    headers["Authorization"] = f"Bearer {_reddit_token['value']}"
    r = httpx.get(f"https://oauth.reddit.com{path}", params={**params, "raw_json": 1},
                  headers=headers, timeout=HTTP_TIMEOUT, follow_redirects=True)
    r.raise_for_status()
    return r.json()


def _reddit_via_web(query: str, subreddit: Optional[str], limit: int) -> list[dict]:
    """Keyless fallback: web search restricted to reddit.com URLs."""
    q = f"{query} reddit r/{subreddit}" if subreddit else f"{query} reddit"
    results = [r for r in _web_search_raw(q, limit * 2) if "reddit.com" in r.get("url", "")]
    return [
        {"title": r["title"], "subreddit": subreddit or "?", "score": "?", "comments": "?",
         "url": r["url"], "text": (r.get("snippet") or "")[:400]}
        for r in results[:limit]
    ]


def _reddit_search_posts(query: str, subreddit: Optional[str], sort: str,
                         time_filter: str, limit: int) -> list[dict]:
    if not _reddit_api_enabled():
        return _reddit_via_web(query, subreddit, limit)
    path = f"/r/{subreddit}/search" if subreddit else "/search"
    params = {"q": query, "sort": sort, "t": time_filter, "limit": limit}
    if subreddit:
        params["restrict_sr"] = 1
    return _reddit_posts(_reddit_get(path, params))


def _reddit_posts(listing: dict) -> list[dict]:
    posts = []
    for child in listing.get("data", {}).get("children", []):
        d = child.get("data", {})
        posts.append({
            "id": d.get("id", ""),
            "title": d.get("title", ""),
            "subreddit": d.get("subreddit", ""),
            "score": d.get("score", 0),
            "comments": d.get("num_comments", 0),
            "url": f"https://www.reddit.com{d.get('permalink', '')}",
            "text": (d.get("selftext") or "").replace("\n", " ")[:400],
            "full_text": d.get("selftext") or "",
        })
    return posts


def _reddit_comments(post_id: str, limit: int = 20) -> list[dict]:
    """Top-level comments of a post via the official API (needs Reddit credentials)."""
    if not _reddit_api_enabled() or not post_id:
        return []
    data = _reddit_get(f"/comments/{post_id}", {"limit": limit, "depth": 1, "sort": "top"})
    out = []
    if not isinstance(data, list) or len(data) < 2:
        return out
    for child in data[1].get("data", {}).get("children", []):
        d = child.get("data", {})
        body = d.get("body") or ""
        if child.get("kind") != "t1" or len(body) < 25 or body in ("[deleted]", "[removed]"):
            continue
        out.append({
            "text": body,
            "score": d.get("score", 0),
            "url": f"https://www.reddit.com{d.get('permalink', '')}",
        })
    return out


def _format_posts(header: str, posts: list[dict]) -> str:
    if not posts:
        return f"{header}\nNo posts found."
    lines = [header]
    for i, p in enumerate(posts, 1):
        stats = f" ({p['score']} upvotes, {p['comments']} comments)" if p["score"] != "?" else ""
        sub = f"[r/{p['subreddit']}] " if p["subreddit"] != "?" else ""
        lines.append(
            f"{i}. {sub}{p['title']}{stats}\n   {p['url']}"
            + (f"\n   {p['text']}" if p["text"] else "")
        )
    return "\n".join(lines)


@tool
def reddit_search(
    query: str,
    subreddit: Optional[str] = None,
    sort: str = "relevance",
    time_filter: str = "year",
    limit: int = 8,
) -> str:
    """Search Reddit for real user experiences, product reviews, and community opinions on
    skincare/beauty. subreddit: e.g. 'SkincareAddiction', 'AsianBeauty', '30PlusSkinCare', 'acne'
    (omit to search all of Reddit). sort: relevance | top | new | comments.
    time_filter: hour | day | week | month | year | all. Cite post URLs in your answer."""
    limit = max(1, min(int(limit), 25))
    try:
        posts = _cached(("reddit", query, subreddit, sort, time_filter, limit),
                        lambda: _reddit_search_posts(query, subreddit, sort, time_filter, limit))
    except Exception as e:
        logger.exception("reddit_search failed")
        return f"Reddit search failed: {e}"
    where = f"r/{subreddit}" if subreddit else "Reddit"
    return _format_posts(f"{where} posts for '{query}':", posts)


@tool
def social_trends(topic: Optional[str] = None, time_filter: str = "week", limit: int = 10) -> str:
    """Find what is trending right now in skincare/beauty communities (Reddit beauty subreddits
    plus recent web coverage of TikTok/Instagram beauty trends).
    topic: optional focus such as 'sunscreen', 'retinol', 'K-beauty', 'acne patches'.
    time_filter: day | week | month. Use this when users ask what's popular, viral, or trending."""
    limit = max(1, min(int(limit), 20))
    subs = "+".join(BEAUTY_SUBREDDITS)

    def _fetch() -> str:
        sections = []
        try:
            if not _reddit_api_enabled():
                posts = _reddit_via_web(f"{topic or 'skincare'} trending {time_filter}", None, limit)
            elif topic:
                posts = _reddit_search_posts(topic, subs, "top", time_filter, limit)
            else:
                posts = _reddit_posts(_reddit_get(f"/r/{subs}/top", {"t": time_filter, "limit": limit}))
            sections.append(_format_posts(f"Top Reddit beauty posts ({time_filter}):", posts))
        except Exception as e:
            logger.exception("social_trends reddit failed")
            sections.append(f"Reddit trends unavailable: {e}")

        q = f"trending {topic or 'skincare'} TikTok Instagram {time.strftime('%B %Y')}"
        try:
            sections.append(_format_results(f"Recent web coverage ('{q}'):", _web_search_raw(q, 5)))
        except Exception as e:
            logger.exception("social_trends web failed")
            sections.append(f"Web trend search unavailable: {e}")
        return "\n\n".join(sections)

    return _cached(("trends", topic, time_filter, limit), _fetch)


@tool
def find_product_reviews(product_name: str, limit: int = 6) -> str:
    """Gather real reviews and opinions about a specific product from Reddit and the web
    (including products NOT in the Ruvisa catalog). Use when the user asks whether a product is
    good, what people think of it, or about side effects people report."""
    limit = max(1, min(int(limit), 15))

    def _fetch() -> str:
        sections = []
        try:
            posts = _reddit_search_posts(product_name, None, "relevance", "all", limit)
            sections.append(_format_posts(f"Reddit discussions of '{product_name}':", posts))
        except Exception as e:
            sections.append(f"Reddit reviews unavailable: {e}")
        q = f"{product_name} review"
        try:
            sections.append(_format_results(f"Web reviews ('{q}'):", _web_search_raw(q, limit)))
        except Exception as e:
            sections.append(f"Web reviews unavailable: {e}")
        return "\n\n".join(sections)

    return _cached(("reviews", product_name.lower(), limit), _fetch)


# ── Page reader ───────────────────────────────────────────────────────────

def _is_public_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


@tool
def read_webpage(url: str, max_chars: int = 4000) -> str:
    """Open a web page and return its readable text. Use after web_search/reddit_search to read
    a promising result in full (an article, a review page, a Reddit thread, a product page)."""
    if not _is_public_url(url):
        return f"Refusing to open '{url}': only public http(s) URLs are allowed."
    max_chars = max(500, min(int(max_chars), 12000))
    try:
        title, text = _cached(("page", url, max_chars), lambda: _fetch_page_text(url, max_chars))
    except Exception as e:
        logger.exception("read_webpage failed")
        return f"Could not read {url}: {e}"
    return f"{title}\n{url}\n\n{text}"


def _fetch_page_text(url: str, max_chars: int) -> tuple[str, str]:
    """Return (title, readable text) for a public web page."""
    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT,
                  follow_redirects=True)
    r.raise_for_status()
    if "html" not in r.headers.get("content-type", "html"):
        return "", r.text[:max_chars]
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = " ".join(soup.get_text(" ", strip=True).split())
    return title, text[:max_chars]


RESEARCH_TOOLS = [web_search, reddit_search, social_trends, find_product_reviews, read_webpage]
