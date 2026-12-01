"""FastAPI service that sends chat requests to OpenAI, Claude (Anthropic) or Ollama."""

import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request

from .config import load_settings
from .providers import ProviderError, build_providers
from .schemas import ChatRequest, ChatResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = load_settings()
    app.state.providers = build_providers(app.state.settings)
    yield


app = FastAPI(title="LLM Gateway", version="1.0.0", lifespan=lifespan)


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """If GATEWAY_API_KEY is set, every /chat call must send it in the X-API-Key header."""
    expected = request.app.state.settings.gateway_api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key header")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/providers")
async def providers(request: Request) -> dict:
    """Which providers are configured, and the default model for each."""
    return {
        name: {"default_model": p.default_model}
        for name, p in request.app.state.providers.items()
    }


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    provider = request.app.state.providers.get(req.provider)
    if provider is None:
        raise HTTPException(
            status_code=400,
            detail=f"Provider '{req.provider}' is not configured. Set its API key in .env.",
        )
    try:
        result = await provider.chat(req)
    except ProviderError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return result
