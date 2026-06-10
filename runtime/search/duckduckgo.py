"""Backward-compatible alias for web search."""

from __future__ import annotations

from runtime.search.web import search_web


def search_duckduckgo(queries: list[str], max_results: int = 2) -> list[dict]:
    return search_web(queries, max_results=max_results)
