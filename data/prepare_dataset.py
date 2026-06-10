"""
Merge HotPotQA + FEVER traces into train/eval splits.

Usage:
    python data/build_traces.py
    python data/build_contradictions.py
    python data/prepare_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def save_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def prepare(
    hotpot_path: Path = DATA_DIR / "hotpot_traces.jsonl",
    fever_path: Path = DATA_DIR / "fever_traces.jsonl",
    output_dir: Path = DATA_DIR,
    eval_size: int = 300,
    seed: int = 42,
):
    hotpot = load_jsonl(hotpot_path)
    fever = load_jsonl(fever_path)
    all_examples = hotpot + fever

    if not all_examples:
        raise FileNotFoundError(
            "No training data found. Run build_traces.py and build_contradictions.py first."
        )

    random.seed(seed)
    random.shuffle(all_examples)

    eval_examples = all_examples[:eval_size]
    train_examples = all_examples[eval_size:]

    train_path = output_dir / "train_data.jsonl"
    eval_path = output_dir / "eval_data.jsonl"
    save_jsonl(train_examples, train_path)
    save_jsonl(eval_examples, eval_path)

    skill_counts: dict[str, int] = {}
    for ex in train_examples:
        s = ex["metadata"]["skill"]
        skill_counts[s] = skill_counts.get(s, 0) + 1

    print(f"Train: {len(train_examples)} → {train_path}")
    print(f"Eval:  {len(eval_examples)} → {eval_path}")
    print("Train skill distribution:")
    for skill, count in sorted(skill_counts.items()):
        print(f"  {skill}: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(eval_size=args.eval_size, seed=args.seed)
