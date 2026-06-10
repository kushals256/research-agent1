"""
Fine-tune SmolLM2-360M for research skills.

For Colab: copy cells into train/finetune.ipynb, or run on a machine with GPU.

Local CPU training is very slow — use Colab free T4 instead.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
MAX_SEQ_LENGTH = 2048


def load_jsonl(path: Path) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def main():
    try:
        from unsloth import FastLanguageModel, is_bfloat16_supported
        from trl import SFTTrainer
        from transformers import TrainingArguments
        from datasets import Dataset
    except ImportError:
        print("Install Unsloth for training: pip install unsloth trl peft accelerate bitsandbytes")
        print("Or use train/finetune.ipynb on Google Colab.")
        return

    train_path = DATA_DIR / "train_data.jsonl"
    eval_path = DATA_DIR / "eval_data.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Run data pipeline first. Missing {train_path}")

    train_raw = load_jsonl(train_path)
    eval_raw = load_jsonl(eval_path) if eval_path.exists() else train_raw[:50]

    print(f"Train: {len(train_raw)} | Eval: {len(eval_raw)}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=64,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    def convert_to_text(example):
        msgs = example["messages"]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    train_dataset = Dataset.from_list([{"messages": ex["messages"]} for ex in train_raw]).map(convert_to_text)
    eval_dataset = Dataset.from_list([{"messages": ex["messages"]} for ex in eval_raw]).map(convert_to_text)

    FastLanguageModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            num_train_epochs=5,
            warmup_steps=10,
            learning_rate=5e-4,
            lr_scheduler_type="cosine",
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=10,
            output_dir=str(OUTPUT_DIR),
            save_strategy="epoch",
            eval_strategy="epoch",
            optim="adamw_8bit",
            weight_decay=0.01,
            seed=42,
        ),
    )

    trainer.train()

    adapter_path = OUTPUT_DIR / "lora_adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"Saved adapter to {adapter_path}")


if __name__ == "__main__":
    main()
