"""
Local multi-step research loop. No API keys required.

decompose → search → extract → gap-detect → follow-up → synthesize
"""

from __future__ import annotations

import json

from runtime.llm.client import LocalResearchLLM
from runtime.search.web import search_web
from runtime.state import KnowledgeGap, ResearchState, SubQuestion


def _fallback_extract(source: dict) -> tuple[list[dict], list[dict]]:
    """Rule-based extraction when the model returns empty or schema-echo output."""
    title = source.get("title", "Source")
    content = source.get("content", "")
    entities = [
        {
            "name": title,
            "entity_type": "Concept",
            "description": content[:200],
            "confidence": 0.7,
            "source_url": source.get("url", ""),
        }
    ]
    relations = []
    for line in content.splitlines():
        line = line.strip()
        if len(line) < 40 or line.startswith("#"):
            continue
        relations.append(
            {
                "source_entity": title,
                "relation_type": "RELATED_TO",
                "target_entity": title,
                "confidence": 0.7,
                "evidence": line[:300],
                "source_url": source.get("url", ""),
            }
        )
        if len(relations) >= 3:
            break
    return entities, relations


def _clean_search_query(query: str) -> str:
    q = query.strip().strip('"').rstrip("?")
    if ":" in q:
        q = q.split(":", 1)[1].strip()
    words = q.split()
    if len(words) > 6:
        q = " ".join(words[:6])
    return q or query


def _dedupe_sources(sources: list[dict]) -> list[dict]:
    seen: set[str] = set()
    deduped = []
    for s in sources:
        url = s.get("url", "")
        if url and url not in seen:
            seen.add(url)
            deduped.append(s)
    return deduped


def _template_synthesis(state: ResearchState) -> tuple[str, list[dict]]:
    sections = []
    citations = []

    for sq in state.sub_questions:
        relevant = [
            r for r in state.relations
            if any(w in r.get("evidence", "").lower() for w in sq.question.lower().split() if len(w) > 4)
        ][:3]

        if not relevant:
            relevant = state.relations[:2]

        lines = []
        for r in relevant:
            line = f"- {r.get('evidence', '')}"
            lines.append(line)
            citations.append(
                {"claim": sq.question, "evidence": r.get("evidence", ""), "source": r.get("source_entity", "")}
            )

        sections.append(f"## {sq.question}\n" + ("\n".join(lines) if lines else "- No evidence found."))

    return "\n\n".join(sections), citations


class ResearchAgent:
    def __init__(self, model_path: str = "HuggingFaceTB/SmolLM2-360M-Instruct", adapter_path: str | None = None):
        self.llm = LocalResearchLLM(model_path=model_path, adapter_path=adapter_path)

    def run(self, query: str, max_iterations: int = 3, verbose: bool = True) -> ResearchState:
        state = ResearchState(original_query=query, max_iterations=max_iterations)

        # --- Step 1: Decomposition ---
        if verbose:
            print("--- DECOMPOSITION ---")
        plan = self.llm.generate("decomposition", f"Research question:\n{query}")
        sub_qs = plan.get("sub_questions", [query])
        state.sub_questions = [SubQuestion(question=q) for q in sub_qs[:5]]
        raw_queries = plan.get("initial_queries") or sub_qs
        state.active_queries = [_clean_search_query(q) for q in raw_queries[:6]]
        state.query_history = list(state.active_queries)

        for iteration in range(max_iterations):
            state.iteration = iteration
            if verbose:
                print(f"\n--- ITERATION {iteration + 1} ---")

            # --- Step 2: Search ---
            if verbose:
                print(f"  Searching: {state.active_queries}")
            web_sources = search_web(state.active_queries)
            state.sources = _dedupe_sources(state.sources + web_sources)

            if verbose:
                print(f"  Found {len(web_sources)} web sources ({len(state.sources)} total)")

            # --- Step 3: Evidence extraction ---
            new_entities = []
            new_relations = []
            for source in web_sources[:4]:
                raw_content = source.get("content", "")[:2000]
                if not raw_content:
                    continue
                title = source.get("title", "Source")
                content = f"## {title}\n{raw_content}"
                extracted = self.llm.generate(
                    "evidence_extraction",
                    f"Source text:\n{content}",
                    max_new_tokens=400,
                )
                if not extracted.get("entities") and not extracted.get("relations"):
                    fb_entities, fb_relations = _fallback_extract(source)
                    new_entities.extend(fb_entities)
                    new_relations.extend(fb_relations)
                    continue
                for e in extracted.get("entities", []):
                    e["source_url"] = source.get("url", "")
                    new_entities.append(e)
                for r in extracted.get("relations", []):
                    r["source_url"] = source.get("url", "")
                    new_relations.append(r)

            state.entities.extend(new_entities)
            state.relations.extend(new_relations)

            if verbose:
                print(f"  Extracted {len(new_entities)} entities, {len(new_relations)} relations")

            # --- Step 4: Gap detection ---
            sq_text = "\n".join(f"- {sq.question}" for sq in state.sub_questions)
            ent_text = ", ".join(e.get("name", "") for e in state.entities[:20]) or "None"
            rel_text = "; ".join(
                f"{r.get('source_entity', '')} -> {r.get('relation_type', '')} -> {r.get('target_entity', '')}"
                for r in state.relations[:15]
            ) or "None"

            gap_result = self.llm.generate(
                "gap_detection",
                f"Sub-questions:\n{sq_text}\n\nEntities:\n{ent_text}\n\nRelations:\n{rel_text}",
            )
            state.gaps = [
                KnowledgeGap(
                    gap_type=g.get("gap_type", "missing_evidence"),
                    severity=float(g.get("severity", 0.5)),
                    description=g.get("description", ""),
                    suggested_queries=g.get("suggested_queries", []),
                )
                for g in gap_result.get("gaps", [])
            ]

            unresolved = [g for g in state.gaps if not g.resolved and g.severity >= 0.3]
            if verbose:
                print(f"  Gaps: {len(state.gaps)} total, {len(unresolved)} unresolved")

            if not unresolved or iteration >= max_iterations - 1:
                break

            # --- Step 5: Follow-up queries ---
            gap_text = "\n".join(f"- {g.description}" for g in unresolved[:3])
            history_text = "\n".join(f"- {q}" for q in state.query_history)
            follow_up = self.llm.generate(
                "follow_up_queries",
                f"Unresolved gaps:\n{gap_text}\n\nQuery history:\n{history_text}",
                max_new_tokens=200,
            )
            new_queries = [
                q for q in follow_up.get("queries", [])
                if q.lower() not in {h.lower() for h in state.query_history}
            ]

            if not new_queries:
                for g in unresolved[:2]:
                    new_queries.extend(g.suggested_queries)

            new_queries = list(dict.fromkeys(_clean_search_query(q) for q in new_queries))[:3]
            if not new_queries:
                break

            state.active_queries = new_queries
            state.query_history.extend(new_queries)

        # --- Step 6: Synthesis ---
        if verbose:
            print("\n--- SYNTHESIS ---")

        evidence_text = "\n".join(f"- {r.get('evidence', '')}" for r in state.relations[:10])
        synth = self.llm.generate(
            "synthesis",
            f"Question: {query}\n\nEvidence:\n{evidence_text or 'No evidence collected.'}",
            max_new_tokens=600,
        )

        answer = synth.get("answer", "")
        if answer and "string —" not in answer and "verbatim quote" not in answer.lower():
            state.final_answer = answer
            state.citations = synth.get("citations", [])
        else:
            state.final_answer, state.citations = _template_synthesis(state)

        if verbose:
            print("  Done.")

        return state
