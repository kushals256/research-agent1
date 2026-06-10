"""
Build contradiction training examples. No API keys required.

Uses HotPotQA comparison questions + programmatic synthetic conflicts
(FEVER's old loading script is broken on modern datasets library).

Usage:
    python data/build_contradictions.py --max-examples 2000
"""

from __future__ import annotations

import argparse
import json
import random
import re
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


def _make_example(skill: str, user: str, assistant: dict, **metadata) -> dict:
    return {
        "messages": [
            {"role": "system", "content": build_system_message(skill)},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(assistant, ensure_ascii=False)},
        ],
        "metadata": {"skill": skill, **metadata},
    }


def _normalize_context(ctx) -> dict[str, list[str]]:
    if isinstance(ctx, dict):
        titles = ctx.get("title", [])
        sentences = ctx.get("sentences", [])
        return {t: sents for t, sents in zip(titles, sentences)}
    return {}


def _normalize_supporting_facts(sf) -> list[tuple[str, int]]:
    if isinstance(sf, dict):
        return list(zip(sf.get("title", []), sf.get("sent_id", [])))
    if isinstance(sf, list):
        return [(row[0], int(row[1])) for row in sf if len(row) >= 2]
    return []


def _get_sentence(context: dict[str, list[str]], title: str, sent_id: int) -> str:
    sents = context.get(title, [])
    if 0 <= sent_id < len(sents):
        return sents[sent_id].strip()
    return ""


def _make_synthetic_conflict(sentence: str) -> str | None:
    """Create a conflicting version by flipping a number or boolean claim."""
    if re.search(r"\b\d{4}\b", sentence):
        return re.sub(
            r"\b(\d{4})\b",
            lambda m: str(int(m.group(1)) + random.choice([-5, 5, 10])),
            sentence,
            count=1,
        )
    if re.search(r"\b(more|less|greater|smaller|older|younger|first|last)\b", sentence, re.I):
        swaps = {
            "more": "less", "less": "more", "greater": "smaller", "smaller": "greater",
            "older": "younger", "younger": "older", "first": "last", "last": "first",
        }
        def swap(m):
            word = m.group(0).lower()
            replacement = swaps.get(word, word)
            return replacement if m.group(0).islower() else replacement.capitalize()
        return re.sub(
            r"\b(more|less|greater|smaller|older|younger|first|last)\b",
            swap, sentence, count=1, flags=re.I,
        )
    return None


def build_from_hotpot_comparison(example: dict, idx: int) -> list[dict]:
    """Build contradiction examples from HotPotQA comparison-type questions."""
    if example.get("type") != "comparison":
        return []

    context = _normalize_context(example.get("context", {}))
    facts = _normalize_supporting_facts(example.get("supporting_facts", {}))
    if len(facts) < 2:
        return []

    passages = []
    for title, sent_id in facts[:2]:
        sent = _get_sentence(context, title, sent_id)
        if sent:
            passages.append((title, sent))

    if len(passages) < 2:
        return []

    (title_a, sent_a), (title_b, sent_b) = passages[0], passages[1]
    question = example.get("question", "")

    contradiction = {
        "claim_a": sent_a,
        "claim_b": sent_b,
        "evidence_a": sent_a,
        "evidence_b": sent_b,
        "resolution_strategy": "note_disagreement",
    }

    return [
        _make_example(
            "contradiction_identification",
            f"Passage A ({title_a}):\n{sent_a}\n\nPassage B ({title_b}):\n{sent_b}\n\n"
            f"Research question: {question}",
            {"contradictions": [contradiction]},
            source="hotpot_comparison",
            id=f"cmp_{idx:05d}",
        ),
        _make_example(
            "evidence_extraction",
            f"Source text:\n## {title_a}\n{sent_a}\n\n## {title_b}\n{sent_b}",
            {
                "entities": [
                    {"name": title_a, "entity_type": "Concept", "description": sent_a[:150], "confidence": 0.85},
                    {"name": title_b, "entity_type": "Concept", "description": sent_b[:150], "confidence": 0.85},
                ],
                "relations": [
                    {
                        "source_entity": title_a,
                        "relation_type": "CONTRADICTS",
                        "target_entity": title_b,
                        "confidence": 0.8,
                        "evidence": sent_b,
                    }
                ],
            },
            source="hotpot_comparison",
            id=f"cmp_{idx:05d}_ext",
        ),
    ]


def build_synthetic_conflict(sentence: str, idx: int) -> list[dict]:
    """Build contradiction from a sentence and its programmatically modified version."""
    conflict = _make_synthetic_conflict(sentence)
    if not conflict or conflict == sentence:
        return []

    return [
        _make_example(
            "contradiction_identification",
            f"Passage A:\n{sentence}\n\nPassage B:\n{conflict}",
            {
                "contradictions": [
                    {
                        "claim_a": sentence,
                        "claim_b": conflict,
                        "evidence_a": sentence,
                        "evidence_b": conflict,
                        "resolution_strategy": "need_third_source",
                    }
                ]
            },
            source="synthetic",
            id=f"syn_{idx:05d}",
        )
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-examples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=str(DATA_DIR / "fever_traces.jsonl"))
    args = parser.parse_args()

    print("Loading HotPotQA for contradiction examples...")
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    print(f"  Loaded {len(ds)} examples")

    random.seed(args.seed)
    all_examples = []

    # Comparison-type HotPotQA examples
    comparison_indices = [i for i, ex in enumerate(ds) if ex.get("type") == "comparison"]
    random.shuffle(comparison_indices)
    for idx in comparison_indices:
        if len(all_examples) >= args.max_examples:
            break
        all_examples.extend(build_from_hotpot_comparison(ds[idx], idx))

    # Synthetic conflicts from sentences with numbers/comparatives
    for idx in range(len(ds)):
        if len(all_examples) >= args.max_examples * 2:
            break
        context = _normalize_context(ds[idx].get("context", {}))
        for title, sents in context.items():
            for sent in sents[:2]:
                if re.search(r"\d{4}|more|less|older|younger|first|last", sent, re.I):
                    all_examples.extend(build_synthetic_conflict(sent, idx))
                    break

    random.shuffle(all_examples)
    all_examples = all_examples[: args.max_examples]

    out_path = Path(args.output)
    _save_jsonl(all_examples, out_path)

    skill_counts: dict[str, int] = {}
    for ex in all_examples:
        s = ex["metadata"]["skill"]
        skill_counts[s] = skill_counts.get(s, 0) + 1

    print(f"\nSaved {len(all_examples)} examples to {out_path}")
    for skill, count in sorted(skill_counts.items()):
        print(f"  {skill}: {count}")


if __name__ == "__main__":
    main()
