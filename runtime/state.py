from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SubQuestion:
    question: str
    answered: bool = False


@dataclass
class KnowledgeGap:
    gap_type: str
    severity: float
    description: str
    suggested_queries: list[str]
    resolved: bool = False


@dataclass
class ResearchState:
    original_query: str
    iteration: int = 0
    max_iterations: int = 3
    sub_questions: list[SubQuestion] = field(default_factory=list)
    active_queries: list[str] = field(default_factory=list)
    query_history: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    gaps: list[KnowledgeGap] = field(default_factory=list)
    final_answer: str = ""
    citations: list[dict] = field(default_factory=list)
