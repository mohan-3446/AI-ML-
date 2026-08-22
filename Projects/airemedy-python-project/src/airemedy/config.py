from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    llm_provider: str = "mock"
    openai_key: str = ""
    openai_model: str = "gpt-5-mini"
    api_base_url: str = "https://api.openai.com/v1"
    anthropic_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"
    gemini_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    dry_run: bool = True
    max_file_bytes: int = 200000
    server_addr: str = "127.0.0.1:8787"


def _getenv(name: str, default: str) -> str:
    return os.environ.get(name) or default


def load() -> Config:
    raw_max = os.environ.get("AIREMEDY_MAX_FILE_BYTES", "")
    try:
        max_file_bytes = int(raw_max)
        if max_file_bytes <= 0:
            raise ValueError
    except ValueError:
        max_file_bytes = 200000
    return Config(
        llm_provider=_getenv("AIREMEDY_LLM_PROVIDER", "mock").lower(),
        openai_key=os.environ.get("OPENAI_API_KEY", ""),
        openai_model=_getenv("OPENAI_MODEL", "gpt-5-mini"),
        api_base_url=_getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        anthropic_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        anthropic_model=_getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        gemini_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model=_getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_base_url=_getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
        dry_run=_getenv("AIREMEDY_DRY_RUN", "true").lower() != "false",
        max_file_bytes=max_file_bytes,
        server_addr=_getenv("AIREMEDY_ADDR", "127.0.0.1:8787"),
    )
