"""Minimal Ollama client for evaluation only."""

from __future__ import annotations

import json
import re
import urllib.request

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


def is_ollama_running() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def ollama_chat(model: str, messages: list[dict], temperature: float = 0.1, timeout: int = 120) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "stream": False, "options": {"temperature": temperature}}
    ).encode()
    req = urllib.request.Request(OLLAMA_CHAT_URL, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read())
    return result.get("message", {}).get("content", "").strip()


def parse_json_response(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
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
