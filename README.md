# LUMO AI — Self-Hosted AI Platform

Built by **Prince Verma** under **ProjectX Hub** (`https://projectxhub.in`).

## Architecture

- **Web App (`apps/web`):** Next.js 15 (React 19), mobile-first dark UI with `#F97316` orange accent, English + Hinglish support, real SSE streaming, and safe Markdown/LaTeX/Code rendering.
- **Core API (`backend/app`):** FastAPI + SQLAlchemy Async (`PostgreSQL` + `pgvector`), Redis rate limiting, Argon2id authentication, fail-closed CSRF, SSRF-safe web fetcher, tool-calling agent loop, and self-hosted inference proxy.
- **Inference:** 100% self-hosted via OpenAI-compatible endpoints (`vLLM`, `llama.cpp`, or local `Ollama`). External hosted AI providers are blocked at runtime.

## Official Model Profiles

| Profile Slug | Display Name | Default Mode |
| :--- | :--- | :--- |
| `lumo-lite` | ⚡ LUMO Lite | `fast` |
| `lumo-pro` | ✦ LUMO Pro | `balanced` |
| `lumo-pro-ultra` | 🚀 LUMO Pro Ultra | `deep` |
| `lumo-argon-ultra` | 🔥 Argon Ultra | `high` |

## Honest Unconfigured Behavior

If a self-hosted LLM, embedding server, SearXNG instance, image generator, sandbox runner, SMTP server, or Razorpay key is not configured, LUMO returns explicit status codes (`MODEL_NOT_CONFIGURED`, `EMBEDDING_NOT_CONFIGURED`, `SANDBOX_NOT_CONFIGURED`, `PAYMENT_PROVIDER_NOT_CONFIGURED`, `EMAIL_NOT_CONFIGURED`) instead of fabricated outputs.

## Production Deployment

Configure `.env` from `.env.example` and deploy with `docker-compose.prod.yml` or `render.yaml` + Vercel (`apps/web`).
