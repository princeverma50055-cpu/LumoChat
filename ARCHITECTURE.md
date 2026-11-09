# LUMO AI — System Architecture (Verified Phase 1)

- **Product:** LUMO AI / LUMO CHAT (*Intelligence Without Limits.*)
- **Owner:** Prince Verma | ProjectX Hub (`https://projectxhub.in`)

## 1. Service Boundaries
1. **Frontend (`apps/web` — Next.js 15 App Router on Vercel):**
   - Renders the black/charcoal & orange-accent mobile-first UI, four-model selector, Markdown/code viewer, and message actions.
   - Must never run GPU inference on Vercel, evaluate math via `Function()`, or call third-party proxies (`pollinations.ai`, OpenAI, Gemini, Groq, OpenRouter).
2. **Core API (`backend/app/main.py` — FastAPI):**
   - Handles Argon2id authentication, HTTP-only session cookies, CSRF validation, DAG conversation persistence, chunked generation sessions, and `/v1/*` API keys.
3. **Self-Hosted AI Inference (`backend/app/ai/client.py` & `orchestrator.py`):**
   - Connects exclusively to self-hosted open-weight model servers (`llama.cpp` or `vLLM`) and marks models `BLOCKED` / `MODEL NOT CONFIGURED` honestly when offline.
4. **Search & Website Research (`backend/app/search/engine.py`):**
   - Queries self-hosted SearXNG (`LUMO_SEARXNG_URL`) and performs SSRF-guarded HTTP readability extraction for public domains (including `https://projectxhub.in`).
5. **Database (`Neon PostgreSQL` + `pgvector`):**
   - Backend-only `DATABASE_URL` persistence for users, sessions, conversations, messages, memories, documents, and audit logs.
