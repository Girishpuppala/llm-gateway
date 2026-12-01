"""Tracing tests: run real requests through the real SDK clients (with fake model servers)
and check the spans that would be sent to Langfuse."""

import json

import httpx2 as httpx  # the OpenAI and Anthropic SDKs use httpx2
import pytest
from anthropic import AsyncAnthropic
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import tracing
from app.config import load_settings
from app.main import app
from app.providers import AnthropicProvider, OllamaProvider, OpenAIProvider


def fake_openai_server(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(200, json={
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": body["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "Paris."}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    })


def fake_anthropic_server(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"] + "-20261101",
        "content": [{"type": "thinking", "thinking": "The user wants the capital.", "signature": "x"},
                    {"type": "text", "text": "Paris."}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 5, "cache_read_input_tokens": 0},
    })


_EXPORTER = InMemorySpanExporter()


@pytest.fixture
def traced_client(monkeypatch):
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    client = TestClient(app)
    client.__enter__()  # app starts with tracing off

    # Switch tracing on with an in-memory exporter, so spans are checked here instead of sent.
    # Langfuse keeps one client per key, so it is created once and reused by every test.
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:9")  # never contacted
    assert tracing.init_tracing(load_settings(), span_exporter=_EXPORTER)
    _EXPORTER.clear()
    from langfuse.openai import AsyncOpenAI

    app.state.tracing = True
    app.state.providers = {
        "openai": OpenAIProvider(
            client=AsyncOpenAI(api_key="x", http_client=httpx.AsyncClient(transport=httpx.MockTransport(fake_openai_server))),
            default_model="gpt-6.1-terra"),
        "ollama": OllamaProvider(
            client=AsyncOpenAI(api_key="ollama", base_url="http://ollama/v1",
                               http_client=httpx.AsyncClient(transport=httpx.MockTransport(fake_openai_server))),
            default_model="llama3.2"),
        "anthropic": AnthropicProvider(
            client=AsyncAnthropic(api_key="x", http_client=httpx.AsyncClient(transport=httpx.MockTransport(fake_anthropic_server))),
            default_model="claude-sonnet-5-5"),
    }
    yield client, _EXPORTER
    tracing._langfuse.flush()
    tracing._langfuse = None  # turn tracing off for other tests without shutting the client down


def spans_by_name(exporter):
    tracing._langfuse.flush() if tracing._langfuse else None
    return {s.name: s for s in exporter.get_finished_spans()}


def attrs(span):
    return dict(span.attributes or {})


CHAT = {"messages": [{"role": "system", "content": "Be brief."},
                     {"role": "user", "content": "Capital of France?"}]}
HEADERS = {"X-User-Id": "girish", "X-Session-Id": "conv-1"}


@pytest.mark.parametrize("provider", ["openai", "ollama", "anthropic"])
def test_trace_shape(traced_client, provider):
    client, exporter = traced_client
    r = client.post("/chat", json={"provider": provider, **CHAT}, headers=HEADERS)
    assert r.status_code == 200, r.text
    assert r.headers["X-Request-Id"]

    spans = spans_by_name(exporter)
    root, gen = spans["handle-chat-request"], spans["generate-response"]
    a_root, a_gen = attrs(root), attrs(gen)

    # nesting: the generation is a child of the root span, in the same trace
    assert gen.parent.span_id == root.context.span_id
    assert gen.context.trace_id == root.context.trace_id
    # observation types
    assert a_root["langfuse.observation.type"] == "span"
    assert a_gen["langfuse.observation.type"] == "generation"
    # root input/output are the conversation and the reply
    assert "Capital of France?" in a_root["langfuse.observation.input"]
    assert "Paris." in a_root["langfuse.observation.output"]
    # model and token usage on the generation (needed for cost)
    assert a_gen["langfuse.observation.model.name"]
    usage = json.loads(a_gen["langfuse.observation.usage_details"])
    # Anthropic: Langfuse keys (input/output). OpenAI wrapper: OpenAI keys, which Langfuse maps itself.
    assert (usage.get("input") or usage.get("prompt_tokens")) and (usage.get("output") or usage.get("completion_tokens"))
    # trace-level attributes reach every observation
    for a in (a_root, a_gen):
        assert a["user.id"] == "girish"
        assert a["session.id"] == "conv-1"
    assert provider in a_root["langfuse.trace.tags"]
    # the gateway's own API key header is never recorded
    assert "X-API-Key" not in json.dumps(a_root)


def test_anthropic_records_thinking_and_exact_model(traced_client):
    client, exporter = traced_client
    client.post("/chat", json={"provider": "anthropic", **CHAT})
    a_gen = attrs(spans_by_name(exporter)["generate-response"])
    assert a_gen["langfuse.observation.model.name"] == "claude-sonnet-5-5-20261101"
    assert "The user wants the capital." in a_gen["langfuse.observation.metadata.thinking"]
    assert "Be brief." in a_gen["langfuse.observation.input"]  # system prompt shown in the input


def test_no_duplicate_sdk_spans(traced_client):
    client, exporter = traced_client
    client.post("/chat", json={"provider": "anthropic", **CHAT})
    names = sorted(s.name for s in (tracing._langfuse.flush() or exporter.get_finished_spans()))
    assert names == ["generate-response", "handle-chat-request"]


def test_provider_error_marks_trace(traced_client):
    client, exporter = traced_client

    def broken(request):
        return httpx.Response(500, json={"error": {"message": "boom"}})

    from langfuse.openai import AsyncOpenAI
    app.state.providers["openai"] = OpenAIProvider(
        client=AsyncOpenAI(api_key="x", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(broken))),
        default_model="gpt-6.1-terra")
    r = client.post("/chat", json={"provider": "openai", **CHAT})
    assert r.status_code == 502
    a_root = attrs(spans_by_name(exporter)["handle-chat-request"])
    assert a_root["langfuse.observation.level"] == "ERROR"


def test_tracing_off_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok", "tracing": False}
