from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any, Protocol

from .models import Action, Plan


class Provider(Protocol):
    def generate_plan(self, prompt: dict[str, str]) -> Plan: ...


def _prompt_text(prompt: dict[str, str]) -> str:
    template = """You are a senior secure software engineer. Analyze one code issue and propose a minimal safe remediation.
Return ONLY valid JSON matching this schema:
{"summary":"string","risk":"low|medium|high","actions":[{"tool":"read_file|search_code|run_tests|run_build|git_diff","args":{"path":"..."}}],"unified_diff":"standard unified diff or empty string","confidence":0.0,"notes":"string"}
Never invent file contents. Prefer a patch that only changes the reported file. Do not add dependencies unless required.
Issue: {title}
Description: {description}
File: {file}
Snippet: {snippet}
Fix hint: {fix_hint}
 Repository context: {repository_context}"""
    for key in ("title", "description", "file", "snippet", "fix_hint", "repository_context"):
        template = template.replace("{" + key + "}", prompt[key])
    return template


def _plan(value: dict[str, Any]) -> Plan:
    return Plan(summary=str(value.get("summary", "")), risk=str(value.get("risk", "")), actions=[Action(tool=str(item.get("tool", "")), args={str(k): str(v) for k, v in item.get("args", {}).items()}) for item in value.get("actions", [])], unified_diff=str(value.get("unified_diff", "")), confidence=float(value.get("confidence", 0)), notes=str(value.get("notes", "")))


def _request(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float = 90) -> dict[str, Any]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={**headers, "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(str(error)) from error
    return raw


class Mock:
    def generate_plan(self, prompt: dict[str, str]) -> Plan:
        return Plan(summary="Review the finding and apply the smallest safe remediation.", risk="medium", actions=[Action("read_file", {"path": prompt["file"]}), Action("run_tests")], confidence=0.72, notes="Mock mode is deterministic and never changes files. Configure an LLM API key for generated patches.")


class OpenAI:
    def __init__(self, key: str, base_url: str, model: str) -> None:
        self.key, self.base_url, self.model = key, base_url, model

    def generate_plan(self, prompt: dict[str, str]) -> Plan:
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        raw = _request(self.base_url.rstrip("/") + "/responses", {"model": self.model, "input": _prompt_text(prompt)}, {"Authorization": f"Bearer {self.key}"})
        text = raw.get("output_text") or _extract_text(raw)
        return _parse_plan(text, "OpenAI")


class Anthropic:
    def __init__(self, key: str, base_url: str, model: str) -> None:
        self.key, self.base_url, self.model = key, base_url, model

    def generate_plan(self, prompt: dict[str, str]) -> Plan:
        if not self.key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        raw = _request(self.base_url.rstrip("/") + "/v1/messages", {"model": self.model, "max_tokens": 4000, "messages": [{"role": "user", "content": _prompt_text(prompt)}]}, {"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        return _parse_plan(_extract_text(raw), "Claude")


class Gemini:
    def __init__(self, key: str, base_url: str, model: str) -> None:
        self.key, self.base_url, self.model = key, base_url, model

    def generate_plan(self, prompt: dict[str, str]) -> Plan:
        if not self.key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        raw = _request(self.base_url.rstrip("/") + f"/models/{self.model}:generateContent", {"contents": [{"role": "user", "parts": [{"text": _prompt_text(prompt)}]}], "generationConfig": {"responseMimeType": "application/json"}}, {"x-goog-api-key": self.key})
        return _parse_plan(_extract_text(raw), "Gemini")


def _extract_text(value: Any) -> str:
    if isinstance(value, dict):
        if isinstance(value.get("output_text"), str):
            return value["output_text"]
        if isinstance(value.get("text"), str):
            return value["text"]
        for child in value.values():
            text = _extract_text(child)
            if text:
                return text
    elif isinstance(value, list):
        for child in value:
            text = _extract_text(child)
            if text:
                return text
    return ""


def _parse_plan(text: str, provider: str) -> Plan:
    clean = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return _plan(json.loads(clean))
    except (json.JSONDecodeError, TypeError) as error:
        raise RuntimeError(f"{provider} returned invalid JSON: {error}; raw={clean}") from error
