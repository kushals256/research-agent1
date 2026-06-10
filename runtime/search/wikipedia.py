"""Free Wikipedia search. No API key required."""

from __future__ import annotations

import time

import wikipedia


def search_wikipedia(queries: list[str], results_per_query: int = 2) -> list[dict]:
    sources = []
    seen_urls: set[str] = set()

    for q in queries:
        try:
            titles = wikipedia.search(q, results=results_per_query)
            for idx, title in enumerate(titles):
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    if page.url in seen_urls:
                        continue
                    seen_urls.add(page.url)
                    sources.append(
                        {
                            "url": page.url,
                            "title": page.title,
                            "content": page.summary + "\n" + page.content[:1500],
                            "relevance_score": 0.8 - idx * 0.1,
                            "query_source": q,
                        }
                    )
                except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError):
                    continue
            time.sleep(1)
        except Exception:
            continue

    return sources
