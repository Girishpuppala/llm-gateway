# LLM Gateway

A small FastAPI service with one `/chat` endpoint that sends your request to **OpenAI**, **Claude (Anthropic)** or **Ollama** (local models). It runs in Docker, and Ollama runs beside it in its own container.

```
client ──► POST /chat {"provider": "anthropic", ...}
              │
          FastAPI gateway ──► OpenAI API
              │          └──► Anthropic API
              └─────────────► Ollama container (local models)
```

## Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Returns `{"status": "ok"}` |
| GET | `/providers` | Lists the configured providers and their default models |
| POST | `/chat` | Sends messages to the provider you choose |
| GET | `/docs` | Interactive API docs where you can try requests |

Example request:

```json
{
  "provider": "anthropic",
  "model": null,
  "messages": [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Explain Docker in one sentence."}
  ],
  "max_tokens": 200
}
```

Response:

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-5-5",
  "content": "Docker packages an app and everything it needs into a container...",
  "usage": {"input_tokens": 24, "output_tokens": 31}
}
```

Leave `model` out to use the provider's default (set in `.env`).

## 1. Install Docker Desktop (Windows, one time)

```powershell
winget install --id Docker.DockerDesktop -e
```

Restart your PC, open **Docker Desktop**, and wait until it says "Engine running". Check it in PowerShell:

```powershell
docker --version
docker compose version
```

## 2. Configure

In the project folder:

```powershell
copy .env.example .env
notepad .env
```

Paste in the keys you have. A provider with no key is switched off; Ollama needs none.

## 3. Run

```powershell
docker compose up -d --build
```

The first run downloads the Python and Ollama images, so it takes a few minutes.

Download a model into Ollama (one time, about 2 GB for llama3.2):

```powershell
docker compose exec ollama ollama pull llama3.2
```

## 4. Try it

Open **http://localhost:8000/docs**, click **POST /chat → Try it out → Execute**.

Or from PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/chat -ContentType "application/json" -Body '{"provider":"ollama","messages":[{"role":"user","content":"Say hello in 5 words"}]}'
```

If you set `GATEWAY_API_KEY` in `.env`, add `-Headers @{"X-API-Key"="your-key"}`.

## Everyday commands

| Task | Command |
| --- | --- |
| See logs | `docker compose logs -f gateway` |
| Stop | `docker compose down` |
| Rebuild after code changes | `docker compose up -d --build` |
| List Ollama models | `docker compose exec ollama ollama list` |

## Run tests

```powershell
uv venv
uv pip install -r requirements.txt pytest httpx
uv run pytest -q
```

The tests use fake providers, so they need no API keys.

## Errors you may see

| Status | Meaning |
| --- | --- |
| 400 | That provider has no API key in `.env` |
| 401 | `GATEWAY_API_KEY` is set and the `X-API-Key` header is missing or wrong |
| 422 | The request body is invalid (unknown provider, empty messages) |
| 502 | The provider returned an error (bad key, unknown model, no credit, Ollama model not pulled) |

## Shipping it

- **Push to GitHub:** `.env` is in `.gitignore`, so your keys stay local. Check with `git status` before committing.
- **Deploy:** any host that runs Docker works (Render, Railway, Fly.io, a VPS). Set the same variables from `.env` in the host's settings rather than uploading the file. Ollama needs a machine with enough RAM (8 GB+), so on small cloud plans deploy only the gateway and use OpenAI/Claude.
- **Set `GATEWAY_API_KEY`** before exposing it to the internet, or anyone can spend your API credits.

## Project layout

```
app/
  main.py        FastAPI app and routes
  providers.py   one adapter per provider
  schemas.py     request/response models
  config.py      settings from environment variables
tests/
  test_app.py    tests with fake providers
Dockerfile
docker-compose.yml
.env.example
```
