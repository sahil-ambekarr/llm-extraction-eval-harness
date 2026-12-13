"""Model runner abstractions for mock, Ollama, and OpenAI-compatible endpoints."""

from abc import ABC, abstractmethod
import json
import os
from typing import Optional
import requests


class BaseModelRunner(ABC):
    """Interface implemented by all LLM model runners."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Return raw model output text for the given prompt."""


class MockModelRunner(BaseModelRunner):
    """Deterministic runner for local testing without external model dependencies."""

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        if "CASE-001" in prompt:
            return json.dumps(
                {
                    "document_id": "CASE-001",
                    "vendor_name": "Northwind Supply Co.",
                    "priority": "high",
                    "items": [
                        {
                            "sku": "NW-104",
                            "description": "CAT6 Shielded Patch Cable 2m",
                            "quantity": 25,
                            "unit": "pcs",
                            "unit_price": 8.5,
                        },
                        {
                            "sku": "NW-208",
                            "description": "24-Port Gigabit Rack Switch",
                            "quantity": 2,
                            "unit": "pcs",
                            "unit_price": 185.0,
                        },
                    ],
                }
            )
        if "CASE-002" in prompt:
            payload = {
                "document_id": "CASE-002",
                "vendor_name": "Contoso Industrial",
                "priority": "medium",
                "items": [
                    {
                        "sku": "CI-440",
                        "description": "DIN Rail Terminal Block",
                        "quantity": 50,
                        "unit": "pcs",
                        "unit_price": 2.25,
                    }
                ],
            }
            return f"```json\n{json.dumps(payload, indent=2)}\n```"

        if "REPAIR:" not in prompt:
            return '{"document_id": "CASE-003", "vendor_name": "Fabrikam Logistics", "priority": "urgent", "items": []}'

        return json.dumps(
            {
                "document_id": "CASE-003",
                "vendor_name": "Fabrikam Logistics",
                "priority": "high",
                "items": [
                    {
                        "sku": "FL-900",
                        "description": "Barcode Thermal Label Roll",
                        "quantity": 10,
                        "unit": "rolls",
                        "unit_price": 14.0,
                    }
                ],
            }
        )


class OllamaModelRunner(BaseModelRunner):
    """Runner targeting a local Ollama instance using JSON format mode."""

    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: Optional[str] = None,
        timeout_seconds: int = 60,
    ) -> None:
        self.model = model
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "format": "json",
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "")


class OpenAICompatibleRunner(BaseModelRunner):
    """Runner for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: int = 60,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAICompatibleRunner")

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "")
