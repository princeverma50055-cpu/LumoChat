
### File 10: `DECISIONS.md`
```markdown
# LUMO — Architectural Decision Records (ADRs)

**Owner:** Prince Verma | ProjectX Hub (`https://projectxhub.in`)

---

## ADR-001: Strict Prohibition of Hosted Third-Party AI APIs
- **Status:** Accepted (Phase 0)
- **Context:** LUMO is an independent AI platform owned by ProjectX Hub. Relying on OpenAI, Gemini, or Anthropic APIs would make LUMO a wrapper rather than an independent platform.
- **Decision:** Prohibit all third-party hosted inference APIs in runtime code and enforce a startup block if their environment variables are detected. Use self-hosted `llama.cpp` (for CPU/single-GPU GGUF inference) and `vLLM` (for multi-GPU production serving).
- **Consequences:** Requires real compute resources for inference; when no model is loaded, LUMO honestly reports `MODEL NOT CONFIGURED` or `AI SERVICE UNAVAILABLE`.

## ADR-002: PostgreSQL 16 with `pgvector` as Unified Store
- **Status:** Accepted (Phase 0)
- **Context:** LUMO requires both complex relational transactions (users, subscriptions, invoices, audit logs) and vector similarity search (LUMO Library RAG and LUMO Memory).
- **Decision:** Use PostgreSQL 16 with the `pgvector` extension rather than a separate proprietary vector database.
- **Consequences:** Guarantees transactional consistency between document metadata, user permissions, and embeddings while keeping infrastructure costs at ₹0 during development.

## ADR-003: CSS Modules + Design Tokens Instead of External UI Component Kits
- **Status:** Accepted (Phase 0)
- **Context:** LUMO requires an original visual identity (dark-first with blue, violet, and cyan accents) that does not copy ChatGPT, Gemini, or Claude.
- **Decision:** Build the LUMO Design System using CSS custom properties (`@lumo/design-tokens`) and scoped CSS Modules.
- **Consequences:** Zero runtime styling overhead, deterministic bundle sizes, and complete visual originality.

## ADR-004: Honest Subsystem State Machine
- **Status:** Accepted (Phase 0)
- **Context:** The owner begins with a ₹0 development budget where external providers (Razorpay, SMTP, high-VRAM vision models) may not be configured immediately.
- **Decision:** Every optional subsystem is governed by explicit configuration flags and health probes. Unconfigured subsystems return deterministic status codes (`PAYMENT PROVIDER NOT CONFIGURED`, `MODEL NOT CONFIGURED`, `AI SERVICE UNAVAILABLE`) rather than mock responses.
- **Consequences:** Eliminates technical debt and ensures production integrity from day one.
