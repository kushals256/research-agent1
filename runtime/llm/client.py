"""Local LLM client for research skills. No API keys required."""

from __future__ import annotations

import json
import re
from pathlib import Path

from prompts.schemas import build_system_message

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


class LocalResearchLLM:
    def __init__(self, model_path: str = DEFAULT_MODEL, adapter_path: str | None = None):
        self.model_path = model_path
        self.adapter_path = adapter_path
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        if self.adapter_path and Path(self.adapter_path).exists():
            from peft import PeftModel

            base = AutoModelForCausalLM.from_pretrained(
                self.model_path, torch_dtype=torch.float32, device_map="cpu"
            )
            self._model = PeftModel.from_pretrained(base, self.adapter_path)
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path, torch_dtype=torch.float32, device_map="cpu"
            )

        self._model.eval()

    def generate(self, skill: str, user_content: str, max_new_tokens: int = 512, retries: int = 3) -> dict:
        self._load()

        import torch

        messages = [
            {"role": "system", "content": build_system_message(skill)},
            {"role": "user", "content": user_content},
        ]

        for attempt in range(retries):
            use_prefix = attempt < 2
            gen_messages = messages + ([{"role": "assistant", "content": "{"}] if use_prefix else [])

            inputs = self._tokenizer.apply_chat_template(
                gen_messages,
                tokenize=True,
                add_generation_prompt=not use_prefix,
                return_tensors="pt",
                continue_final_message=use_prefix,
            )
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.1 if attempt == 0 else 0.3,
                    do_sample=attempt > 0,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            text = self._tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            if use_prefix:
                text = "{" + text

            parsed = self._parse_json(text)
            if parsed is None and skill == "decomposition":
                parsed = self._parse_decomposition_prose(text)

            if parsed is not None and not self._is_schema_echo(parsed):
                return self._normalize_parsed(parsed)

        return {}

    @staticmethod
    def _repair_json(text: str) -> str:
        text = re.sub(r"(\d+\.\d+)-(\d+\.\d+)", r"\1", text)
        text = text.replace("Person|Organization|Concept|Technology|Event|Publication", "Concept")
        text = text.replace(
            "DEVELOPED_BY|USES|PART_OF|RELATED_TO|CONTRADICTS|COMPARED_TO", "RELATED_TO"
        )
        return text

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = LocalResearchLLM._repair_json(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return None

    @staticmethod
    def _parse_decomposition_prose(text: str) -> dict | None:
        sub_match = re.search(
            r"(?:sub[- ]?questions?|Sub[- ]?questions?)\s*:?\s*\n((?:\s*\d+[\.\)]\s*.+\n?)+)",
            text,
            re.IGNORECASE,
        )
        query_match = re.search(
            r"(?:initial\s+)?queries?\s*:?\s*\n((?:\s*\d+[\.\)]\s*.+\n?)+)",
            text,
            re.IGNORECASE,
        )
        if not sub_match and not query_match:
            return None

        def _numbered_items(block: str) -> list[str]:
            items = []
            for line in block.splitlines():
                m = re.match(r"\s*\d+[\.\)]\s*(.+)", line.strip())
                if m:
                    items.append(m.group(1).strip().strip('"'))
            return items

        result: dict = {}
        if sub_match:
            result["sub_questions"] = _numbered_items(sub_match.group(1))
        if query_match:
            result["initial_queries"] = _numbered_items(query_match.group(1))
        return result or None

    @staticmethod
    def _is_schema_echo(parsed: dict) -> bool:
        entities = parsed.get("entities", [])
        if entities:
            real = [e for e in entities if e.get("name") and e["name"] != "string"]
            return len(real) == 0

        relations = parsed.get("relations", [])
        if relations:
            real = [
                r
                for r in relations
                if r.get("source_entity") and r["source_entity"] != "string"
            ]
            return len(real) == 0

        return False

    @staticmethod
    def _normalize_parsed(parsed: dict) -> dict:
        for entity in parsed.get("entities", []):
            conf = entity.get("confidence")
            if isinstance(conf, str) and "0.0" in conf:
                entity["confidence"] = 0.8
        for relation in parsed.get("relations", []):
            conf = relation.get("confidence")
            if isinstance(conf, str) and "0.0" in conf:
                relation["confidence"] = 0.8
        return parsed
