# ResearchSLM-360M

Fine-tune **SmolLM2-360M** for structured research skills and run a multi-step loop: decompose → web search → extract evidence → detect gaps → synthesize. Built for **$0** (Colab free T4, no paid API keys).

## Links

| Resource | URL |
|----------|-----|
| **LoRA adapter** | [kushalicious/research-slm-360m-lora](https://huggingface.co/kushalicious/research-slm-360m-lora) |
| **Training dataset** | [kushalicious/research-slm-dataset](https://huggingface.co/datasets/kushalicious/research-slm-dataset) |
| **Base model** | [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |

## What it does

Trains 7 research skills as JSON-structured outputs:

- Question decomposition
- Search planning
- Evidence extraction
- Gap detection
- Contradiction identification
- Follow-up query generation
- Grounded synthesis

The runtime agent runs these in a loop with **free web search** (DuckDuckGo) — no OpenAI/Anthropic keys required.

## Results (rule-based eval, 30 examples)

| Model | Overall |
|-------|---------|
| Base SmolLM2-360M | 66.1% |
| Fine-tuned LoRA | **67.8%** |

Strongest skills after fine-tuning: follow-up queries, gap detection, synthesis (100%). See [`eval/results/summary.json`](eval/results/summary.json).

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/kushalicious/research-slm.git
cd research-slm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download model from Hugging Face

```bash
pip install huggingface_hub
huggingface-cli download kushalicious/research-slm-360m-lora --local-dir lora_adapter
```

### 3. Run the research agent

```bash
python -m runtime.main "What caused the fall of the Roman Empire?" --adapter lora_adapter
```

### 4. Evaluate

```bash
python eval/evaluate.py --adapter-path lora_adapter --max-examples 30
python eval/evaluate_ollama.py --compare --fast --adapter-path lora_adapter
```

## Training (Google Colab)

1. Download dataset: `huggingface-cli download kushalicious/research-slm-dataset --repo-type dataset --local-dir data`
2. Open [`train/finetune.ipynb`](train/finetune.ipynb) → **Runtime → T4 GPU**
3. Upload `train_data.jsonl` + `eval_data.jsonl` (or use downloaded files)
4. Run all cells (~15–20 min)

## Rebuild dataset from scratch

```bash
python data/build_traces.py --max-examples 2000
python data/build_contradictions.py --max-examples 1500
python data/prepare_dataset.py --eval-size 500
```

## Project structure

```
├── data/           # Dataset builders (HotPotQA + synthetic contradictions)
├── prompts/        # JSON schemas per research skill
├── runtime/        # Multi-step research loop + web search
├── eval/           # Rule-based + Ollama judge evaluation
└── train/          # Colab fine-tuning notebook
```

## Stack

| Component | Tool |
|-----------|------|
| Base model | SmolLM2-360M-Instruct |
| Fine-tuning | Unsloth + LoRA (r=16) on Colab T4 |
| Search | DuckDuckGo (`ddgs`) + page enrichment |
| Inference | Local CPU/Mac or Colab GPU |
| Eval | Rule-based rubric + optional Ollama judge |

## License

Code: MIT. Model weights inherit [SmolLM2 license](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct). Training data derived from [HotPotQA](https://hotpotqa.github.io/) (CC BY-SA 4.0).
