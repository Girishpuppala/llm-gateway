"""One small adapter per provider. Each turns our common request into that provider's API call."""

from dataclasses import dataclass

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from .config import Settings
from .schemas import ChatRequest, ChatResponse, Usage


class ProviderNotConfigured(Exception):
    """The provider's API key (or URL) is missing."""


class ProviderError(Exception):
    """The provider returned an error or could not be reached."""


@dataclass
class OpenAIProvider:
    client: AsyncOpenAI
    default_model: str
    name: str = "openai"
    max_tokens_param: str = "max_completion_tokens"  # newer OpenAI models use this name

    async def chat(self, req: ChatRequest) -> ChatResponse:
        model = req.model or self.default_model
        kwargs = {"model": model, "messages": [m.model_dump() for m in req.messages]}
        if req.max_tokens:
            kwargs[self.max_tokens_param] = req.max_tokens
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        try:
            resp = await self.client.chat.completions.create(**kwargs)
        except Exception as e:  # the SDK raises many error types; pass the message on
            raise ProviderError(f"{self.name}: {e}") from e
        usage = resp.usage
        return ChatResponse(
            provider=self.name,
            model=resp.model or model,
            content=resp.choices[0].message.content or "",
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", None),
                output_tokens=getattr(usage, "completion_tokens", None),
            ),
        )


@dataclass
class OllamaProvider(OpenAIProvider):
    """Ollama has an OpenAI-compatible API at /v1, so it reuses the OpenAI adapter."""

    name: str = "ollama"
    max_tokens_param: str = "max_tokens"


@dataclass
class AnthropicProvider:
    client: AsyncAnthropic
    default_model: str
    name: str = "anthropic"

    async def chat(self, req: ChatRequest) -> ChatResponse:
        model = req.model or self.default_model
        # Claude takes the system prompt as a separate field, not as a message.
        system = "\n\n".join(m.content for m in req.messages if m.role == "system")
        messages = [m.model_dump() for m in req.messages if m.role != "system"]
        kwargs = {"model": model, "messages": messages, "max_tokens": req.max_tokens or 1024}
        if system:
            kwargs["system"] = system
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        try:
            resp = await self.client.messages.create(**kwargs)
        except Exception as e:
            raise ProviderError(f"{self.name}: {e}") from e
        text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        return ChatResponse(
            provider=self.name,
            model=resp.model or model,
            content=text,
            usage=Usage(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens),
        )


def build_providers(s: Settings) -> dict:
    """Create a provider for each one that is configured. Ollama needs no key, only a URL."""
    providers = {
        "ollama": OllamaProvider(
            client=AsyncOpenAI(
                base_url=s.ollama_base_url.rstrip("/") + "/v1",
                api_key="ollama",  # Ollama ignores the key, but the SDK requires one
                timeout=s.request_timeout,
            ),
            default_model=s.ollama_model,
        )
    }
    if s.openai_api_key:
        providers["openai"] = OpenAIProvider(
            client=AsyncOpenAI(api_key=s.openai_api_key, timeout=s.request_timeout),
            default_model=s.openai_model,
        )
    if s.anthropic_api_key:
        providers["anthropic"] = AnthropicProvider(
            client=AsyncAnthropic(api_key=s.anthropic_api_key, timeout=s.request_timeout),
            default_model=s.anthropic_model,
        )
    return providers
