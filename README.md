# LUMO — Intelligence Without Limits.

**Official Product:** LUMO (Main Product: LUMO CHAT)  
**Parent Organization:** ProjectX Hub ([https://projectxhub.in](https://projectxhub.in))  
**Founder & Owner:** Prince Verma — Founder & Owner, LUMO | ProjectX Hub  

LUMO is an independent, full-stack AI platform engineered for intelligent conversations, live web research, sandboxed code assistance, multimodal vision, speech interaction, document RAG, autonomous tool-using agents, and an OpenAI-protocol-compatible developer API (`lumo_live_` / `lumo_test_`).

---

## Core Engineering Principles

1. **100% Independent AI Infrastructure:** LUMO never connects to OpenAI, Gemini, Anthropic, Groq, Together AI, or OpenRouter at runtime. All inference runs on self-hosted model servers (`llama.cpp`, `Ollama` for local dev, or `vLLM` for GPU clusters).
2. **Strict Technical Honesty:** No hardcoded chatbot replies, no simulated token streaming, no fabricated citations, and no fake payment completions. If a model or external provider (such as Razorpay or Whisper) is not configured, LUMO reports the exact status (`MODEL NOT CONFIGURED`, `AI SERVICE UNAVAILABLE`, `PAYMENT PROVIDER NOT CONFIGURED`).
3. **Clear Model Distinction:** LUMO distinguishes between self-hosted open-weight checkpoints (used in Phases 4–13) and the long-term original LUMO foundation model research pipeline (Phase 14).

---

## Deployment Topologies (₹0 Development vs. Production)

### Path A: Zero-Budget Development & Testing Environment (₹0 Cost)
- Runs PostgreSQL 16 (`pgvector`), Redis 7, and SearXNG locally via Docker Compose.
- Runs small quantized open-weight GGUF models (e.g., Qwen2.5-1.5B/3B-Instruct Q4_K_M) on CPU/iGPU via `llama.cpp`.
- Unconfigured optional features (Razorpay, GPU Vision, SMTP) gracefully report their disabled state without crashing.

### Path B: Production Environment
- Dedicated Linux server(s) behind Nginx with TLS 1.3.
- Dedicated GPU instance running `vLLM` or CUDA-compiled `llama-server`.
- Managed or dedicated PostgreSQL 16 + encrypted backups, Redis 7, Prometheus/Grafana observability, and live Razorpay webhook verification.

---

## Phase 0 Quickstart Commands

### 1. Create and Validate Environment Configuration
```bash
cp .env.example .env
python3 scripts/setup/validate_env.py
