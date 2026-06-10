"""Free web search via DuckDuckGo. No API key required."""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
from urllib.parse import unquote, urlparse


def _get_ddgs():
    try:
        from ddgs import DDGS

        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS

        return DDGS


def _wikipedia_title(url: str) -> str | None:
    path = urlparse(url).path
    if "/wiki/" not in path:
        return None
    title = unquote(path.split("/wiki/", 1)[1]).replace("_", " ")
    return title or None


def _fetch_wikipedia_content(url: str, max_chars: int = 2000) -> str | None:
    try:
        import wikipedia
    except ImportError:
        return None

    title = _wikipedia_title(url)
    if not title:
        return None

    try:
        page = wikipedia.page(title, auto_suggest=False)
        return (page.summary + "\n" + page.content[:max_chars]).strip()
    except Exception:
        return None


def _fetch_page_text(url: str, max_chars: int = 2000) -> str | None:
    wiki = _fetch_wikipedia_content(url, max_chars=max_chars)
    if wiki:
        return wiki

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "research-agent/1.0 (+local research loop)"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None

    html = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", "", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars] if text else None


def _enrich_content(source: dict, min_chars: int = 400, max_chars: int = 2000) -> dict:
    content = source.get("content", "")
    if len(content) >= min_chars:
        return source

    url = source.get("url", "")
    if not url:
        return source

    fetched = _fetch_page_text(url, max_chars=max_chars)
    if fetched:
        source = dict(source)
        source["content"] = fetched
    return source


def search_web(queries: list[str], max_results: int = 3, enrich_pages: bool = True) -> list[dict]:
    DDGS = _get_ddgs()
    sources: list[dict] = []
    seen_urls: set[str] = set()

    with DDGS() as ddgs:
        for q in queries:
            try:
                for idx, result in enumerate(ddgs.text(q, max_results=max_results)):
                    url = result.get("href", "")
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)

                    source = {
                        "url": url,
                        "title": result.get("title", ""),
                        "content": result.get("body", ""),
                        "relevance_score": 0.8 - idx * 0.1,
                        "query_source": q,
                    }
                    if enrich_pages:
                        source = _enrich_content(source)
                    sources.append(source)
            except Exception:
                continue
            time.sleep(0.5)

    return sources
