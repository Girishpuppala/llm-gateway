"""Settings, read from environment variables (or a .env file via docker compose)."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    anthropic_api_key: str | None
    ollama_base_url: str
    openai_model: str
    anthropic_model: str
    ollama_model: str
    gateway_api_key: str | None  # if set, clients must send it in the X-API-Key header
    request_timeout: float


def load_settings() -> Settings:
    def env(name: str, default: str | None = None) -> str | None:
        value = os.getenv(name, default)
        return value.strip() if value and value.strip() else default

    return Settings(
        openai_api_key=env("OPENAI_API_KEY"),
        anthropic_api_key=env("ANTHROPIC_API_KEY"),
        ollama_base_url=env("OLLAMA_BASE_URL", "http://localhost:11434"),
        openai_model=env("OPENAI_MODEL", "gpt-6.1-terra"),
        anthropic_model=env("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        ollama_model=env("OLLAMA_MODEL", "llama3.2"),
        gateway_api_key=env("GATEWAY_API_KEY"),
        request_timeout=float(env("REQUEST_TIMEOUT", "120")),
    )
