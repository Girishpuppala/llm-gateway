"""Request and response shapes. FastAPI validates these and shows them in /docs."""

from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    provider: Literal["openai", "anthropic", "ollama"]
    model: str | None = Field(default=None, description="Leave empty to use the provider's default model")
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=32000)
    temperature: float | None = Field(default=None, ge=0, le=2)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "provider": "ollama",
                    "messages": [
                        {"role": "system", "content": "You are a concise assistant."},
                        {"role": "user", "content": "Explain Docker in one sentence."},
                    ],
                    "max_tokens": 200,
                }
            ]
        }
    }


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class ChatResponse(BaseModel):
    provider: str
    model: str
    content: str
    usage: Usage
