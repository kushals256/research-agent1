"""
Run the local research agent. No API keys required.

Usage:
    python -m runtime.main "What are the causes and effects of climate change?"
    python -m runtime.main "Compare Python and Rust for systems programming" --adapter outputs/lora_adapter
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runtime.graph import ResearchAgent


def main():
    parser = argparse.ArgumentParser(description="Local research agent (360M)")
    parser.add_argument("query", type=str, help="Research question")
    parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--adapter", type=str, default=None, help="Path to LoRA adapter")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    agent = ResearchAgent(model_path=args.model, adapter_path=args.adapter)
    state = agent.run(args.query, max_iterations=args.max_iterations)

    if args.json:
        output = {
            "query": state.original_query,
            "answer": state.final_answer,
            "citations": state.citations,
            "sub_questions": [sq.question for sq in state.sub_questions],
            "entities_found": len(state.entities),
            "relations_found": len(state.relations),
            "sources_used": len(state.sources),
            "iterations": state.iteration + 1,
        }
        print(json.dumps(output, indent=2))
    else:
        print("\n" + "=" * 60)
        print("RESEARCH REPORT")
        print("=" * 60)
        print(f"\nQuestion: {state.original_query}\n")
        print(state.final_answer)
        if state.citations:
            print("\n--- Citations ---")
            for c in state.citations[:5]:
                print(f"  • {c.get('evidence', '')[:120]}...")


if __name__ == "__main__":
    main()
