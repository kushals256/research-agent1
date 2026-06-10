"""
Build training traces from HotPotQA using rule-based label construction.

No API keys or LLM calls required.

Usage:
    python data/build_traces.py --max-examples 5000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prompts.schemas import build_system_message

DATA_DIR = Path(__file__).resolve().parent


def _save_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def _make_example(skill: str, user_content: str, assistant_content: dict | str, **metadata) -> dict:
    if isinstance(assistant_content, dict):
        assistant_content = json.dumps(assistant_content, ensure_ascii=False)
    return {
        "messages": [
            {"role": "system", "content": build_system_message(skill)},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "metadata": {"skill": skill, **metadata},
    }


def _normalize_supporting_facts(sf) -> list[tuple[str, int]]:
    if isinstance(sf, dict):
        titles = sf.get("title", [])
        sent_ids = sf.get("sent_id", [])
        return list(zip(titles, sent_ids))
    if isinstance(sf, list):
        return [(row[0], int(row[1])) for row in sf if len(row) >= 2]
    return []


def _normalize_context(ctx) -> dict[str, list[str]]:
    if isinstance(ctx, dict):
        titles = ctx.get("title", [])
        sentences = ctx.get("sentences", [])
        return {t: sents for t, sents in zip(titles, sentences)}
    return {}


def _get_sentence(context: dict[str, list[str]], title: str, sent_id: int) -> str:
    sents = context.get(title, [])
    if 0 <= sent_id < len(sents):
        return sents[sent_id].strip()
    return ""


def _build_context_text(context: dict[str, list[str]], titles: list[str], max_chars: int = 3000) -> str:
    parts = []
    total = 0
    for title in titles:
        sents = context.get(title, [])
        block = f"## {title}\n" + "\n".join(sents)
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def _sub_question_for_title(title: str, question: str) -> str:
    clean_title = title.replace("_", " ")
    return f"What does '{clean_title}' contribute to answering: {question}"


def build_from_hotpot(example: dict, idx: int) -> list[dict]:
    question = example["question"]
    answer = example.get("answer", "")
    facts = _normalize_supporting_facts(example.get("supporting_facts", []))
    context = _normalize_context(example.get("context", {}))

    if len(facts) < 2:
        return []

    examples = []
    unique_titles = list(dict.fromkeys(t for t, _ in facts))
    sub_questions = [_sub_question_for_title(t, question) for t in unique_titles]
    search_queries = unique_titles.copy()

    examples.append(
        _make_example(
            "decomposition",
            f"Research question:\n{question}",
            {"sub_questions": sub_questions, "initial_queries": search_queries},
            source="hotpot_qa",
            id=f"hotpot_{idx:05d}",
            q_type=example.get("type", "unknown"),
        )
    )

    for sq, title in zip(sub_questions, unique_titles):
        examples.append(
            _make_example(
                "search_planning",
                f"Sub-question: {sq}\n\nResearch context: Investigating '{question}'",
                {"queries": [title, f"{title} {question[:60]}"]},
                source="hotpot_qa",
                id=f"hotpot_{idx:05d}_sp",
            )
        )

    entities = []
    relations = []
    for title in unique_titles:
        entities.append(
            {
                "name": title.replace("_", " "),
                "entity_type": "Concept",
                "description": f"Wikipedia article relevant to: {question[:80]}",
                "confidence": 0.9,
            }
        )

    for title, sent_id in facts:
        evidence = _get_sentence(context, title, sent_id)
        if not evidence:
            continue
        relations.append(
            {
                "source_entity": title.replace("_", " "),
                "relation_type": "RELATED_TO",
                "target_entity": question[:60],
                "confidence": 0.95,
                "evidence": evidence,
            }
        )

    context_text = _build_context_text(context, unique_titles)
    if entities and relations and context_text:
        examples.append(
            _make_example(
                "evidence_extraction",
                f"Source text:\n{context_text}",
                {"entities": entities, "relations": relations},
                source="hotpot_qa",
                id=f"hotpot_{idx:05d}_ext",
            )
        )

    held_out_idx = idx % len(facts)
    held_title, held_sent_id = facts[held_out_idx]
    held_evidence = _get_sentence(context, held_title, held_sent_id)
    partial_relations = [r for r in relations if r["evidence"] != held_evidence]
    partial_entities = [e for e in entities if e["name"] != held_title.replace("_", " ")]

    sq_text = "\n".join(f"- {sq}" for sq in sub_questions)
    ent_text = ", ".join(e["name"] for e in partial_entities) or "None"
    rel_text = "; ".join(
        f"{r['source_entity']} -> {r['relation_type']} -> {r['target_entity']}"
        for r in partial_relations[:10]
    ) or "None"

    gap = {
        "gap_type": "missing_evidence",
        "severity": 0.9,
        "description": f"No information retrieved from '{held_title.replace('_', ' ')}'",
        "suggested_queries": [held_title.replace("_", " ")],
    }

    examples.append(
        _make_example(
            "gap_detection",
            f"Sub-questions:\n{sq_text}\n\nEntities:\n{ent_text}\n\nRelations:\n{rel_text}",
            {"gaps": [gap]},
            source="hotpot_qa",
            id=f"hotpot_{idx:05d}_gap",
        )
    )

    history = search_queries[: max(1, len(search_queries) - 1)]
    examples.append(
        _make_example(
            "follow_up_queries",
            f"Unresolved gaps:\n- {gap['description']}\n\nQuery history:\n"
            + "\n".join(f"- {q}" for q in history),
            {"queries": gap["suggested_queries"]},
            source="hotpot_qa",
            id=f"hotpot_{idx:05d}_fu",
        )
    )

    citations = [
        {"claim": r["target_entity"], "evidence": r["evidence"], "source": r["source_entity"]}
        for r in relations[:5]
    ]
    examples.append(
        _make_example(
            "synthesis",
            f"Question: {question}\n\nEvidence:\n"
            + "\n".join(f"- {r['evidence']}" for r in relations[:5]),
            {"answer": answer, "citations": citations},
            source="hotpot_qa",
            id=f"hotpot_{idx:05d}_syn",
        )
    )

    return examples


def validate_example(example: dict) -> bool:
    skill = example.get("metadata", {}).get("skill", "")
    assistant = example["messages"][-1]["content"]
    user = example["messages"][1]["content"]

    try:
        data = json.loads(assistant)
    except json.JSONDecodeError:
        return False

    if skill == "evidence_extraction":
        for rel in data.get("relations", []):
            evidence = rel.get("evidence", "")
            if evidence and evidence not in user:
                return False

    if skill == "decomposition":
        subs = data.get("sub_questions", [])
        if len(subs) < 2 or len(subs) > 6:
            return False

    if skill == "gap_detection" and not data.get("gaps"):
        return False

    return True


def main():
    parser = argparse.ArgumentParser(description="Build training traces from HotPotQA")
    parser.add_argument("--max-examples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=str(DATA_DIR / "hotpot_traces.jsonl"))
    args = parser.parse_args()

    print("Loading HotPotQA (distractor, train split)...")
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    print(f"  Loaded {len(ds)} examples")

    random.seed(args.seed)
    indices = list(range(len(ds)))
    random.shuffle(indices)
    indices = indices[: args.max_examples]

    all_examples = []
    for i, idx in enumerate(indices):
        built = build_from_hotpot(ds[idx], idx)
        for ex in built:
            if validate_example(ex):
                all_examples.append(ex)
        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(indices)} → {len(all_examples)} examples")

    out_path = Path(args.output)
    _save_jsonl(all_examples, out_path)

    skill_counts: dict[str, int] = {}
    for ex in all_examples:
        skill = ex["metadata"]["skill"]
        skill_counts[skill] = skill_counts.get(skill, 0) + 1

    print(f"\nSaved {len(all_examples)} examples to {out_path}")
    for skill, count in sorted(skill_counts.items()):
        print(f"  {skill}: {count}")


if __name__ == "__main__":
    main()
