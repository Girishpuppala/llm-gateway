"""One small adapter per provider. Each turns our common request into that provider's API call."""

from dataclasses import dataclass

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from . import tracing
from .config import Settings
from .schemas import ChatRequest, ChatResponse, Usage

GENERATION_NAME = "generate-response"  # same name for every provider, so dashboards can compare them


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
        if tracing.tracing_enabled():
            # Extra arguments read by Langfuse's OpenAI wrapper (not sent to the model)
            kwargs["name"] = GENERATION_NAME
            kwargs["metadata"] = {"provider": self.name}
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
        max_tokens = req.max_tokens or 1024
        kwargs = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if system:
            kwargs["system"] = system
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature

        with tracing.anthropic_generation(
            model=model, messages=messages, system=system or None,
            params={"max_tokens": max_tokens, "temperature": req.temperature},
        ) as generation:
            try:
                resp = await self.client.messages.create(**kwargs)
            except Exception as e:
                if generation is not None:
                    generation.update(level="ERROR", status_message=str(e))
                raise ProviderError(f"{self.name}: {e}") from e

            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            if generation is not None:
                thinking = "".join(getattr(b, "thinking", "") or "" for b in resp.content
                                   if getattr(b, "type", "") == "thinking")
                usage_details = {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens}
                cache_read = getattr(resp.usage, "cache_read_input_tokens", None)
                if cache_read:
                    usage_details["cache_read_input_tokens"] = cache_read
                generation.update(
                    model=resp.model or model,  # the exact model version that answered
                    output={"role": "assistant", "content": text},
                    usage_details=usage_details,
                    metadata={"provider": self.name, "stop_reason": resp.stop_reason,
                              **({"thinking": thinking} if thinking else {})},
                )

        return ChatResponse(
            provider=self.name,
            model=resp.model or model,
            content=text,
            usage=Usage(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens),
        )


def build_providers(s: Settings) -> dict:
    """Create a provider for each one that is configured. Ollama needs no key, only a URL."""
    if tracing.tracing_enabled():
        # Langfuse's drop-in client records every OpenAI-compatible call as a generation
        from langfuse.openai import AsyncOpenAI as OpenAIClient
    else:
        OpenAIClient = AsyncOpenAI

    providers = {
        "ollama": OllamaProvider(
            client=OpenAIClient(
                base_url=s.ollama_base_url.rstrip("/") + "/v1",
                api_key="ollama",  # Ollama ignores the key, but the SDK requires one
                timeout=s.request_timeout,
            ),
            default_model=s.ollama_model,
        )
    }
    if s.openai_api_key:
        providers["openai"] = OpenAIProvider(
            client=OpenAIClient(api_key=s.openai_api_key, timeout=s.request_timeout),
            default_model=s.openai_model,
        )
    if s.anthropic_api_key:
        providers["anthropic"] = AnthropicProvider(
            client=AsyncAnthropic(api_key=s.anthropic_api_key, timeout=s.request_timeout),
            default_model=s.anthropic_model,
        )
    return providers
