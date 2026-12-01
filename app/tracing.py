"""Langfuse tracing for the gateway.

Tracing switches on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.
Without them every function here is a no-op, so the gateway works the same as before.

What one trace looks like (one /chat request = one trace):

    handle-chat-request   (span: user messages in, assistant reply out)
    └── generate-response (generation: model, token usage, cost)
"""

from contextlib import contextmanager, nullcontext

from .config import Settings

APP_VERSION = "1.1.0"

_langfuse = None  # the Langfuse client, set by init_tracing()


def init_tracing(settings: Settings, span_exporter=None) -> bool:
    """Create the Langfuse client. Call once at startup, before the LLM clients are built."""
    global _langfuse
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        _langfuse = None
        return False
    from langfuse import Langfuse, is_langfuse_span

    _langfuse = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
        environment=settings.langfuse_environment,
        release=APP_VERSION,
        # Export only spans created by Langfuse. The Anthropic SDK also emits its own
        # spans, which would show every Claude call twice.
        should_export_span=is_langfuse_span,
        span_exporter=span_exporter,  # only used by the tests
    )
    return True


def tracing_enabled() -> bool:
    return _langfuse is not None


def shutdown_tracing() -> None:
    """Send any traces still in memory. Call when the app stops."""
    global _langfuse
    if _langfuse is not None:
        _langfuse.shutdown()
        _langfuse = None


@contextmanager
def trace_chat_request(*, provider: str, model: str, messages: list[dict], user_id: str | None,
                       session_id: str | None, request_id: str, params: dict):
    """Wrap one /chat request in a root span and set trace-level attributes.

    Yields the root span (or None when tracing is off). Set its output with
    record_chat_output() once the reply is known.
    """
    if _langfuse is None:
        yield None
        return
    from langfuse import propagate_attributes

    # Attributes set here are copied to every observation in this trace.
    with propagate_attributes(
        user_id=user_id,
        session_id=session_id,
        tags=[provider],
        version=APP_VERSION,
        metadata={"provider": provider, "route": "/chat"},
    ):
        with _langfuse.start_as_current_observation(
            name="handle-chat-request",
            as_type="span",
            input=messages,  # what a reviewer needs: the conversation, not raw request JSON
            metadata={"request_id": request_id, "requested_model": model, **params},
        ) as span:
            yield span


def record_chat_output(span, *, content: str | None = None, error: str | None = None) -> None:
    if span is None:
        return
    if error:
        span.update(level="ERROR", status_message=error)
    else:
        span.update(output=content)


@contextmanager
def anthropic_generation(*, model: str, messages: list[dict], system: str | None, params: dict):
    """Manual generation for Claude calls (OpenAI and Ollama are traced by Langfuse's OpenAI wrapper).

    Yields the generation (or None when tracing is off).
    """
    if _langfuse is None:
        with nullcontext() as nothing:
            yield nothing
        return
    # Show the full prompt the model saw, in OpenAI-style role/content format.
    shown_input = ([{"role": "system", "content": system}] if system else []) + messages
    with _langfuse.start_as_current_observation(
        name="generate-response",
        as_type="generation",
        model=model,
        input=shown_input,
        model_parameters={k: v for k, v in params.items() if v is not None},
    ) as generation:
        yield generation
