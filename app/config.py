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
    # Langfuse tracing (switched on only when both keys are set)
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str
    langfuse_environment: str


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
        langfuse_public_key=env("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=env("LANGFUSE_SECRET_KEY"),
        langfuse_base_url=env("LANGFUSE_BASE_URL") or env("LANGFUSE_HOST") or "https://cloud.langfuse.com",
        langfuse_environment=env("LANGFUSE_TRACING_ENVIRONMENT", "development"),
    )
