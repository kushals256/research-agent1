"""JSON output schemas for each research skill."""

SKILLS = [
    "decomposition",
    "search_planning",
    "evidence_extraction",
    "gap_detection",
    "contradiction_identification",
    "follow_up_queries",
    "synthesis",
]

SCHEMAS = {
    "decomposition": """{
  "sub_questions": ["string — 2-5 distinct sub-questions"],
  "initial_queries": ["string — 1-2 search queries per sub-question"]
}""",
    "search_planning": """{
  "queries": ["string — targeted search queries for this sub-question"]
}""",
    "evidence_extraction": """{
  "entities": [{"name": "string", "entity_type": "Person|Organization|Concept|Technology|Event|Publication", "description": "string", "confidence": 0.0-1.0}],
  "relations": [{"source_entity": "string", "relation_type": "DEVELOPED_BY|USES|PART_OF|RELATED_TO|CONTRADICTS|COMPARED_TO", "target_entity": "string", "confidence": 0.0-1.0, "evidence": "verbatim quote from source"}]
}""",
    "gap_detection": """{
  "gaps": [{"gap_type": "missing_evidence|unanswered_subquestion|confidence|reflection", "severity": 0.0-1.0, "description": "string", "suggested_queries": ["string"]}]
}""",
    "contradiction_identification": """{
  "contradictions": [{"claim_a": "string", "claim_b": "string", "evidence_a": "verbatim quote", "evidence_b": "verbatim quote", "resolution_strategy": "trust_source_a|trust_source_b|note_disagreement|need_third_source"}]
}""",
    "follow_up_queries": """{
  "queries": ["string — novel search queries not already in history"]
}""",
    "synthesis": """{
  "answer": "string — comprehensive answer grounded in evidence",
  "citations": [{"claim": "string", "evidence": "verbatim quote", "source": "string"}]
}""",
}

SYSTEM_PROMPTS = {
    "decomposition": (
        "You are an expert research planner. Break down complex research questions into "
        "2-5 distinct sub-questions and generate effective web search queries. Output valid JSON only."
    ),
    "search_planning": (
        "You are an expert search planner. Given a sub-question and context, generate "
        "1-2 highly targeted web search queries. Output valid JSON only."
    ),
    "evidence_extraction": (
        "You are an expert knowledge extractor. Extract entities and relationships from text. "
        "Evidence must be verbatim quotes from the source. Output valid JSON only."
    ),
    "gap_detection": (
        "You are an expert research gap detector. Identify missing information that prevents "
        "fully answering the sub-questions. Provide specific search queries to resolve gaps. "
        "Output valid JSON only."
    ),
    "contradiction_identification": (
        "You are an expert at detecting contradictions in research evidence. Identify conflicting "
        "claims and propose resolution strategies. Output valid JSON only."
    ),
    "follow_up_queries": (
        "You are an expert research query generator. Given unresolved gaps and query history, "
        "generate novel follow-up search queries. Output valid JSON only."
    ),
    "synthesis": (
        "You are an expert research analyst. Synthesize a grounded answer using ONLY the provided "
        "evidence. Cite verbatim quotes. Output valid JSON only."
    ),
}


def build_system_message(skill: str) -> str:
    schema = SCHEMAS.get(skill, "{}")
    prompt = SYSTEM_PROMPTS.get(skill, "You are a research agent. Output valid JSON only.")
    return f"{prompt}\n\nOutput schema:\n{schema}"
