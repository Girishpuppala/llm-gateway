"""FastAPI service that sends chat requests to OpenAI, Claude (Anthropic) or Ollama."""

import secrets
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response

from . import tracing
from .config import load_settings
from .providers import ProviderError, build_providers
from .schemas import ChatRequest, ChatResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = load_settings()
    # Tracing must start before the LLM clients are built, so they get Langfuse's wrapper.
    app.state.tracing = tracing.init_tracing(app.state.settings)
    app.state.providers = build_providers(app.state.settings)
    yield
    tracing.shutdown_tracing()  # send any traces still waiting in memory


app = FastAPI(title="LLM Gateway", version=tracing.APP_VERSION, lifespan=lifespan)


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """If GATEWAY_API_KEY is set, every /chat call must send it in the X-API-Key header."""
    expected = request.app.state.settings.gateway_api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key header")


@app.get("/health")
async def health(request: Request) -> dict:
    return {"status": "ok", "tracing": request.app.state.tracing}


@app.get("/providers")
async def providers(request: Request) -> dict:
    """Which providers are configured, and the default model for each."""
    return {
        name: {"default_model": p.default_model}
        for name, p in request.app.state.providers.items()
    }


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
async def chat(
    req: ChatRequest,
    request: Request,
    response: Response,
    x_user_id: str | None = Header(default=None, description="Optional: your app's user ID, shown in Langfuse"),
    x_session_id: str | None = Header(default=None, description="Optional: groups the turns of one conversation in Langfuse"),
) -> ChatResponse:
    request_id = uuid.uuid4().hex
    response.headers["X-Request-Id"] = request_id

    provider = request.app.state.providers.get(req.provider)
    if provider is None:
        raise HTTPException(
            status_code=400,
            detail=f"Provider '{req.provider}' is not configured. Set its API key in .env.",
        )

    with tracing.trace_chat_request(
        provider=req.provider,
        model=req.model or provider.default_model,
        messages=[m.model_dump() for m in req.messages],
        user_id=x_user_id,
        session_id=x_session_id,
        request_id=request_id,
        params={"max_tokens": req.max_tokens, "temperature": req.temperature},
    ) as span:
        try:
            result = await provider.chat(req)
        except ProviderError as e:
            tracing.record_chat_output(span, error=str(e))
            raise HTTPException(status_code=502, detail=str(e)) from e
        tracing.record_chat_output(span, content=result.content)
    return result
