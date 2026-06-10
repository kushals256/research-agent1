"""
Evaluate research SLM per-skill and end-to-end. No API keys required.

Usage:
    python eval/evaluate.py --model-path outputs/lora_adapter
    python eval/evaluate.py --model-path HuggingFaceTB/SmolLM2-360M-Instruct  # baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.rubric import EvalResult, score_skill
from runtime.llm.client import LocalResearchLLM

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_jsonl(path: Path) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def evaluate_per_skill(llm: LocalResearchLLM, eval_data: list[dict], max_examples: int = 50) -> list[EvalResult]:
    results = []
    for i, ex in enumerate(eval_data[:max_examples]):
        skill = ex["metadata"]["skill"]
        user_prompt = ex["messages"][1]["content"]

        parsed = llm.generate(skill, user_prompt)
        response = json.dumps(parsed, ensure_ascii=False) if parsed else ""
        scores = score_skill(skill, response, user_prompt)

        results.append(
            EvalResult(
                test_id=ex["metadata"].get("id", f"eval_{i}"),
                skill=skill,
                prompt=user_prompt[:200],
                response=response[:500],
                scores=scores,
            )
        )
        print(f"  [{i+1}] {skill}: {sum(s.score for s in scores)}/{len(scores)*3}")

    return results


def print_summary(results: list[EvalResult], label: str):
    by_skill: dict[str, list[EvalResult]] = {}
    for r in results:
        by_skill.setdefault(r.skill, []).append(r)

    print(f"\n{'='*60}")
    print(f"EVAL SUMMARY: {label}")
    print(f"{'='*60}")
    for skill, skill_results in sorted(by_skill.items()):
        avg = sum(r.percentage for r in skill_results) / len(skill_results)
        print(f"  {skill}: {avg:.1f}% ({len(skill_results)} examples)")
    overall = sum(r.percentage for r in results) / len(results) if results else 0
    print(f"\n  Overall: {overall:.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--eval-data", type=str, default=str(DATA_DIR / "eval_data.jsonl"))
    parser.add_argument("--max-examples", type=int, default=50)
    parser.add_argument(
        "--output",
        type=str,
        default=str(RESULTS_DIR / "latest.json"),
        help="Save results JSON (pass '' to skip)",
    )
    args = parser.parse_args()

    eval_data = load_jsonl(Path(args.eval_data))
    if not eval_data:
        print(f"No eval data at {args.eval_data}. Run data/prepare_dataset.py first.")
        return

    label = args.adapter_path or args.model_path
    print(f"Loading model: {label}")
    llm = LocalResearchLLM(model_path=args.model_path, adapter_path=args.adapter_path)

    print(f"Evaluating {min(args.max_examples, len(eval_data))} examples...")
    results = evaluate_per_skill(llm, eval_data, args.max_examples)
    print_summary(results, label)

    if args.output and args.output.strip():
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(
                [
                    {
                        "test_id": r.test_id,
                        "skill": r.skill,
                        "percentage": r.percentage,
                        "scores": [{"name": s.name, "score": s.score, "explanation": s.explanation} for s in r.scores],
                    }
                    for r in results
                ],
                f,
                indent=2,
            )
        print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
