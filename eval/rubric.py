"""Rule-based scoring rubric for research skills. No API keys required."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class RubricScore:
    name: str
    score: int
    explanation: str

    def __post_init__(self):
        self.score = max(0, min(3, self.score))


@dataclass
class EvalResult:
    test_id: str
    skill: str
    prompt: str
    response: str
    scores: list[RubricScore] = field(default_factory=list)

    @property
    def total_score(self) -> int:
        return sum(s.score for s in self.scores)

    @property
    def max_score(self) -> int:
        return len(self.scores) * 3

    @property
    def percentage(self) -> float:
        return (self.total_score / self.max_score * 100) if self.max_score else 0.0


def parse_json_response(response: str) -> dict | None:
    text = response.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def score_valid_json(response: str) -> RubricScore:
    data = parse_json_response(response)
    if data is not None:
        return RubricScore("valid_json", 3, "Valid JSON output")
    if "{" in response and "}" in response:
        return RubricScore("valid_json", 1, "Contains JSON-like structure but failed parse")
    return RubricScore("valid_json", 0, "No valid JSON")


def score_decomposition(response: str, user_prompt: str) -> list[RubricScore]:
    scores = [score_valid_json(response)]
    data = parse_json_response(response)
    if not data:
        scores.append(RubricScore("sub_questions", 0, "Cannot evaluate"))
        return scores

    subs = data.get("sub_questions", [])
    if 2 <= len(subs) <= 5:
        scores.append(RubricScore("sub_questions", 3, f"{len(subs)} sub-questions"))
    elif len(subs) >= 1:
        scores.append(RubricScore("sub_questions", 1, f"Only {len(subs)} sub-question(s)"))
    else:
        scores.append(RubricScore("sub_questions", 0, "No sub-questions"))

    queries = data.get("initial_queries", [])
    original = user_prompt.replace("Research question:\n", "").strip().lower()
    novel = [q for q in queries if q.lower() != original]
    if len(novel) >= 2:
        scores.append(RubricScore("search_queries", 3, f"{len(novel)} distinct queries"))
    elif len(novel) >= 1:
        scores.append(RubricScore("search_queries", 2, "1 distinct query"))
    else:
        scores.append(RubricScore("search_queries", 0, "Queries copy the original question"))

    return scores


def score_evidence_extraction(response: str, user_prompt: str) -> list[RubricScore]:
    scores = [score_valid_json(response)]
    data = parse_json_response(response)
    if not data:
        return scores

    relations = data.get("relations", [])
    if not relations:
        scores.append(RubricScore("evidence_grounding", 0, "No relations extracted"))
        return scores

    grounded = sum(1 for r in relations if r.get("evidence", "") in user_prompt)
    ratio = grounded / len(relations)
    if ratio >= 0.8:
        scores.append(RubricScore("evidence_grounding", 3, f"{grounded}/{len(relations)} verbatim"))
    elif ratio >= 0.5:
        scores.append(RubricScore("evidence_grounding", 2, f"{grounded}/{len(relations)} verbatim"))
    else:
        scores.append(RubricScore("evidence_grounding", 0, f"Only {grounded}/{len(relations)} verbatim"))

    return scores


def score_gap_detection(response: str) -> list[RubricScore]:
    scores = [score_valid_json(response)]
    data = parse_json_response(response)
    if not data:
        return scores

    gaps = data.get("gaps", [])
    if not gaps:
        scores.append(RubricScore("gaps_found", 0, "No gaps identified"))
        return scores

    with_queries = sum(1 for g in gaps if g.get("suggested_queries"))
    if with_queries == len(gaps):
        scores.append(RubricScore("gaps_found", 3, f"{len(gaps)} gaps with suggested queries"))
    else:
        scores.append(RubricScore("gaps_found", 1, f"{len(gaps)} gaps, some missing queries"))

    return scores


def score_follow_up(response: str, user_prompt: str) -> list[RubricScore]:
    scores = [score_valid_json(response)]
    data = parse_json_response(response)
    if not data:
        return scores

    queries = data.get("queries", [])
    history = set()
    if "Query history:" in user_prompt:
        for line in user_prompt.split("Query history:")[1].split("\n"):
            line = line.strip().lstrip("- ").lower()
            if line:
                history.add(line)

    novel = [q for q in queries if q.lower() not in history]
    if novel:
        scores.append(RubricScore("novel_queries", 3, f"{len(novel)} novel queries"))
    else:
        scores.append(RubricScore("novel_queries", 0, "All queries repeat history"))

    return scores


def score_contradiction(response: str) -> list[RubricScore]:
    scores = [score_valid_json(response)]
    data = parse_json_response(response)
    if not data:
        return scores

    contradictions = data.get("contradictions", [])
    if contradictions:
        has_resolution = any(c.get("resolution_strategy") for c in contradictions)
        scores.append(
            RubricScore(
                "contradictions",
                3 if has_resolution else 2,
                f"{len(contradictions)} contradiction(s) identified",
            )
        )
    else:
        scores.append(RubricScore("contradictions", 0, "No contradictions found"))

    return scores


def score_skill(skill: str, response: str, user_prompt: str = "") -> list[RubricScore]:
    if skill == "decomposition":
        return score_decomposition(response, user_prompt)
    if skill == "evidence_extraction":
        return score_evidence_extraction(response, user_prompt)
    if skill == "gap_detection":
        return score_gap_detection(response)
    if skill == "follow_up_queries":
        return score_follow_up(response, user_prompt)
    if skill == "contradiction_identification":
        return score_contradiction(response)
    return [score_valid_json(response)]
