"""Tests run without any API keys: real providers are swapped for fakes."""

from fastapi.testclient import TestClient

from app.main import app
from app.providers import ProviderError
from app.schemas import ChatRequest, ChatResponse, Usage


class FakeProvider:
    default_model = "fake-model"

    def __init__(self, name: str, fail: bool = False):
        self.name = name
        self.fail = fail
        self.last_request: ChatRequest | None = None

    async def chat(self, req: ChatRequest) -> ChatResponse:
        self.last_request = req
        if self.fail:
            raise ProviderError(f"{self.name}: upstream exploded")
        return ChatResponse(
            provider=self.name,
            model=req.model or self.default_model,
            content=f"echo: {req.messages[-1].content}",
            usage=Usage(input_tokens=3, output_tokens=2),
        )


def make_client(monkeypatch, gateway_key: str | None = None, **providers) -> TestClient:
    if gateway_key:
        monkeypatch.setenv("GATEWAY_API_KEY", gateway_key)
    else:
        monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    client = TestClient(app)
    client.__enter__()  # runs the lifespan, which loads settings
    app.state.providers = providers
    return client


def body(provider="ollama", **extra):
    return {"provider": provider, "messages": [{"role": "user", "content": "hi"}], **extra}


def test_health(monkeypatch):
    c = make_client(monkeypatch)
    assert c.get("/health").json() == {"status": "ok"}


def test_chat_routes_to_provider(monkeypatch):
    fake = FakeProvider("anthropic")
    c = make_client(monkeypatch, anthropic=fake)
    r = c.post("/chat", json=body("anthropic", model="claude-x", max_tokens=50))
    assert r.status_code == 200
    assert r.json() == {
        "provider": "anthropic",
        "model": "claude-x",
        "content": "echo: hi",
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    assert fake.last_request.max_tokens == 50


def test_unconfigured_provider_is_400(monkeypatch):
    c = make_client(monkeypatch, ollama=FakeProvider("ollama"))
    r = c.post("/chat", json=body("openai"))
    assert r.status_code == 400
    assert "not configured" in r.json()["detail"]


def test_provider_error_is_502(monkeypatch):
    c = make_client(monkeypatch, ollama=FakeProvider("ollama", fail=True))
    r = c.post("/chat", json=body("ollama"))
    assert r.status_code == 502
    assert "upstream exploded" in r.json()["detail"]


def test_validation_rejects_bad_input(monkeypatch):
    c = make_client(monkeypatch, ollama=FakeProvider("ollama"))
    assert c.post("/chat", json={"provider": "ollama", "messages": []}).status_code == 422
    assert c.post("/chat", json=body("gemini")).status_code == 422


def test_gateway_api_key(monkeypatch):
    c = make_client(monkeypatch, gateway_key="s3cret", ollama=FakeProvider("ollama"))
    assert c.post("/chat", json=body()).status_code == 401
    assert c.post("/chat", json=body(), headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/chat", json=body(), headers={"X-API-Key": "s3cret"}).status_code == 200


def test_anthropic_adapter_moves_system_prompt():
    """The Claude adapter must send the system message separately."""
    import asyncio

    from app.providers import AnthropicProvider

    captured = {}

    class FakeMessages:
        async def create(self, **kwargs):
            captured.update(kwargs)

            class Block:
                type = "text"
                text = "ok"

            class U:
                input_tokens = 1
                output_tokens = 1

            class Resp:
                content = [Block()]
                model = kwargs["model"]
                usage = U()

            return Resp()

    class FakeClient:
        messages = FakeMessages()

    provider = AnthropicProvider(client=FakeClient(), default_model="claude-default")
    req = ChatRequest(
        provider="anthropic",
        messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
    )
    out = asyncio.run(provider.chat(req))
    assert out.content == "ok"
    assert captured["system"] == "be brief"
    assert captured["messages"] == [{"role": "user", "content": "hi"}]
    assert captured["max_tokens"] == 1024
    assert captured["model"] == "claude-default"
