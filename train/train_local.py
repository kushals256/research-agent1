"""
Train ResearchSLM-360M locally on Mac (MPS). No Colab needed.

Usage:
    python train/train_local.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "lora_adapter"

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
MAX_SEQ_LENGTH = 1024
MAX_TRAIN_EXAMPLES = 3000
MAX_STEPS = 250


def load_jsonl(path: Path) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def get_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    return torch.device("cpu"), "cpu"


def main():
    import os

    # Load HF token from .env (gitignored) — never commit tokens
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()
                os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]
                break

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    device, device_name = get_device()
    print(f"Device: {device_name}")

    train_path = DATA_DIR / "train_data.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}")

    train_raw = load_jsonl(train_path)
    random.seed(42)
    random.shuffle(train_raw)
    train_raw = train_raw[:MAX_TRAIN_EXAMPLES]
    print(f"Training on {len(train_raw)} examples, max_steps={MAX_STEPS}")

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device_name in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map={"": device_name} if device_name != "cpu" else None,
    )

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def convert_to_text(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    train_dataset = Dataset.from_list(
        [{"messages": ex["messages"]} for ex in train_raw]
    ).map(convert_to_text)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            output_dir=str(PROJECT_ROOT / "outputs"),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            max_steps=MAX_STEPS,
            learning_rate=2e-4,
            warmup_steps=20,
            lr_scheduler_type="cosine",
            logging_steps=25,
            save_strategy="no",
            fp16=device_name == "cuda",
            optim="adamw_torch",
            weight_decay=0.01,
            seed=42,
            report_to="none",
            dataset_text_field="text",
            max_length=MAX_SEQ_LENGTH,
        ),
    )

    print("Starting training...")
    trainer.train()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"\nDone! Adapter saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
