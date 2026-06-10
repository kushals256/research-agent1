"""
Evaluate research quality using Ollama as judge. Free, no API key.

The Ollama judge itself is fast (~5-15 sec/question).
The slow part is running the 360M research loop on CPU (~2-5 min/question).

Usage:
    ollama pull llama3.2:1b

    # Judge only — you provide answer + evidence (fast, ~10 sec)
    python eval/evaluate_ollama.py --judge-only \\
        --question "What caused the fall of the Roman Empire?" \\
        --answer "The empire fell due to..." \\
        --evidence "- Rome was sacked in 410 AD"

    # Full compare: loop vs one-shot (slow, ~3-5 min/question on CPU)
    python eval/evaluate_ollama.py --compare --max-questions 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.ollama_client import is_ollama_running, ollama_chat, parse_json_response

JUDGE_SYSTEM = """You are an expert research evaluator. Score the research output on 4 dimensions (0-3 each):
- grounding: Are claims supported by the provided evidence? (3=all grounded, 0=mostly hallucinated)
- completeness: Does it address the full question? (3=fully, 0=misses main points)
- contradiction_handling: Does it note conflicts when evidence disagrees? (3=explicitly, 0=ignores or N/A)
- overall: Overall research quality (3=excellent, 0=poor)

Output valid JSON only:
{"grounding": 0-3, "completeness": 0-3, "contradiction_handling": 0-3, "overall": 0-3, "explanation": "brief reason"}"""


def judge(model: str, question: str, answer: str, evidence: str = "", mode: str = "loop") -> dict:
    t0 = time.time()
    prompt = f"""Research question: {question}

Mode: {mode}

Answer:
{answer}

Retrieved evidence:
{evidence or 'None (one-shot, no search)'}

Score this output."""
    raw = ollama_chat(
        model,
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
    )
    scores = parse_json_response(raw) or {
        "grounding": 0, "completeness": 0, "contradiction_handling": 0,
        "overall": 0, "explanation": "JSON parse failed",
    }
    scores["_judge_time_sec"] = round(time.time() - t0, 1)
    return scores


def run_one_shot(model_path: str, adapter_path: str | None, question: str) -> tuple[str, float]:
    t0 = time.time()
    from runtime.llm.client import LocalResearchLLM
    llm = LocalResearchLLM(model_path=model_path, adapter_path=adapter_path)
    result = llm.generate("synthesis", f"Question: {question}\n\nAnswer this research question comprehensively.")
    answer = result.get("answer", json.dumps(result))
    return answer, round(time.time() - t0, 1)


def run_loop(
    model_path: str, adapter_path: str | None, question: str, max_iterations: int = 2
) -> tuple[str, str, float]:
    t0 = time.time()
    from runtime.graph import ResearchAgent
    agent = ResearchAgent(model_path=model_path, adapter_path=adapter_path)
    state = agent.run(question, max_iterations=max_iterations, verbose=False)
    evidence = "\n".join(f"- {r.get('evidence', '')}" for r in state.relations[:8])
    return state.final_answer, evidence, round(time.time() - t0, 1)


def main():
    parser = argparse.ArgumentParser(description="Evaluate with Ollama judge")
    parser.add_argument("--judge-only", action="store_true", help="Judge a provided answer (fast)")
    parser.add_argument("--compare", action="store_true", help="Run loop vs one-shot then judge (slow)")
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--answer", type=str, default="")
    parser.add_argument("--evidence", type=str, default="")
    parser.add_argument("--judge-model", type=str, default="llama3.2:1b")
    parser.add_argument("--model-path", type=str, default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--max-questions", type=int, default=3)
    parser.add_argument("--max-iterations", type=int, default=2, help="Research loop depth (1 = fast)")
    parser.add_argument("--fast", action="store_true", help="1 question, 1 iteration (~3-4 min on CPU)")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if not is_ollama_running():
        print("ERROR: Ollama not running. Run: ollama serve")
        sys.exit(1)

    if args.fast:
        args.max_questions = 1
        args.max_iterations = 1
        if not args.output:
            args.output = str(Path(__file__).parent / "results" / "ollama_compare_fast.json")
        print("Fast mode: 1 question, 1 loop iteration (~3-4 min on CPU)")

    # Fast path: judge only
    if args.judge_only:
        if not args.question or not args.answer:
            print("ERROR: --judge-only requires --question and --answer")
            sys.exit(1)
        scores = judge(args.judge_model, args.question, args.answer, args.evidence)
        print(f"Scores ({scores['_judge_time_sec']}s): {scores}")
        return

    # Load benchmark questions
    bench_path = Path(__file__).parent.parent / "data" / "seed_queries.json"
    with open(bench_path) as f:
        questions = [q["question"] for q in json.load(f)[: args.max_questions]]

    if args.question:
        questions = [args.question]

    results = []
    loop_wins = 0

    for i, q in enumerate(questions):
        print(f"\n[{i+1}/{len(questions)}] {q[:70]}...")

        if args.compare:
            print("  Running one-shot...")
            one_shot, t_one = run_one_shot(args.model_path, args.adapter_path, q)
            s_one = judge(args.judge_model, q, one_shot, mode="one-shot")
            print(f"  One-shot: {t_one}s | judge: {s_one['_judge_time_sec']}s | overall={s_one.get('overall')}")

            print("  Running research loop...")
            loop_ans, evidence, t_loop = run_loop(
                args.model_path, args.adapter_path, q, max_iterations=args.max_iterations
            )
            s_loop = judge(args.judge_model, q, loop_ans, evidence, mode="loop")
            print(f"  Loop: {t_loop}s | judge: {s_loop['_judge_time_sec']}s | overall={s_loop.get('overall')}")

            winner = "loop" if s_loop.get("overall", 0) > s_one.get("overall", 0) else (
                "one-shot" if s_one.get("overall", 0) > s_loop.get("overall", 0) else "tie"
            )
            if winner == "loop":
                loop_wins += 1

            results.append({
                "question": q,
                "one_shot": {"answer": one_shot[:300], "scores": s_one, "time_sec": t_one},
                "loop": {"answer": loop_ans[:300], "scores": s_loop, "time_sec": t_loop},
                "winner": winner,
            })
        else:
            loop_ans, evidence, t_loop = run_loop(
                args.model_path, args.adapter_path, q, max_iterations=args.max_iterations
            )
            s_loop = judge(args.judge_model, q, loop_ans, evidence)
            print(f"  Loop: {t_loop}s | judge: {s_loop['_judge_time_sec']}s | overall={s_loop.get('overall')}")
            results.append({"question": q, "scores": s_loop, "time_sec": t_loop})

    if args.compare and results:
        print(f"\n{'='*50}")
        print(f"LOOP WINS: {loop_wins}/{len(results)}")
        print(f"{'='*50}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
