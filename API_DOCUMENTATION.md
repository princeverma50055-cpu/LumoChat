# LUMO AI — Production API Documentation

**Organization:** ProjectX Hub (`https://projectxhub.in`) | **Owner:** Prince Verma

## 1. Core Chat & Inference Endpoints

### `POST /api/lumo` (Next.js Edge/Server Proxy)
- **Request JSON:** `{"prompt": "string", "model_slug": "lumo-pro", "thinking_level": "fast", "history": []}`
- **Success (`200 OK`):** `{"content": "...", "model": "lumo-pro", "thinking": "fast", "status": "READY"}`
- **Validation Error (`422`):** Unknown `model_slug` or empty prompt.
- **Unconfigured (`503`):** `{"status": "MODEL NOT CONFIGURED", "detail": "..."}` when no self-hosted inference backend is reachable.

### `POST /api/v1/ai/generate` & `GET /api/v1/ai/models`
- `GET /api/v1/ai/models`: Lists the 4 official LUMO profiles (`lumo-lite`, `lumo-pro`, `lumo-pro-ultra`, `lumo-argon-ultra`) and runtime `status`.
- `POST /api/v1/ai/generate`: Executes non-streaming or SSE streaming inference (`text/event-stream`), deterministic greeting/identity/math shortcuts, and `LongFormSessionManager` continuation (`"continue"`).

## 2. Authentication, Search, RAG, Multimodal & Agents
- `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `POST /api/v1/auth/logout`, `GET /api/v1/users/me` (Argon2id + HttpOnly session + `X-CSRF-Token`).
- `POST /api/v1/search/query`: SSRF-protected SearXNG + live website research crawler.
- `POST /api/v1/library/documents`: Upload & chunk `.md`, `.txt`, `.pdf`, `.docx`, `.csv`, `.json`, and 24+ code formats (`MAX_UPLOAD_BYTES = 25 MB`).
- `POST /api/v1/vision/analyze`, `POST /api/v1/voice/stt`, `POST /api/v1/voice/tts`.
- `POST /api/v1/memories`, `POST /api/v1/agents/{id}/runs` (with sensitive-secret rejection and human-approval gating).
