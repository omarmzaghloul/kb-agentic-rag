"""Synchronous Gemini JSON generation shared by the language agents."""

import json
from dataclasses import asdict

import requests


class GeminiClient:
    offline = False

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model
        self.api_key = api_key
        self.total_tokens: int | None = 0

    def ask(self, instruction: str, payload: dict) -> dict:
        if not self.api_key:
            raise ValueError("Set GEMINI_API_KEY in .env to use chat.")
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self.api_key},
            json={
                "systemInstruction": {"parts": [{"text": instruction}]},
                "contents": [{"role": "user", "parts": [
                    {"text": json.dumps(payload, ensure_ascii=False, default=asdict)}
                ]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        tokens = data.get("usageMetadata", {}).get("totalTokenCount")
        if self.total_tokens is None or tokens is None:
            self.total_tokens = None
        else:
            self.total_tokens += tokens
        candidates = data.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        if not text:
            raise ValueError("Gemini returned no answer content.")
        result = json.loads(text)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object from Gemini.")
        return result
