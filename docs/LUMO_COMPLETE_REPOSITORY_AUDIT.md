# LUMO PRO — Complete Repository Audit

- **Owner:** Prince Verma
- **Organization:** ProjectX Hub (`https://projectxhub.in`)
- **Audit Scope:** `LumoChat-main (14).zip` (972 total entries, 4,597,111 bytes uncompressed)
- **Audit Status:** Structural manifest audit complete for root, `app/`, `apps/web/`, and `backend/` (~500 entries); remaining 472 entries (`services/`, `research/`, `packages/`, `infra/`, `deploy/`, remaining tests) MUST be verified via `python3 scripts/audit_repo.py` in the local workspace before deleting or deprecating any file.

---

## 1. Current Architecture Overview

The repository currently operates as a **multi-provider AI web platform** rather than an independent foundation-model repository:

1. **Body (Frontend — `apps/web/`):** Next.js 15 application with authentication, workspace chat UI (`LumoChatWorkspace.tsx`), admin model panel (`/admin/models`), and 30+ Next.js API proxy routes under `apps/web/src/app/api/lumo/**`.
2. **Backend API (`backend/app/`):** FastAPI service with PostgreSQL/SQLAlchemy models, JWT/cookie auth, rate limiting, CSRF protection, pgvector memory (`unified_pgvector_memory.py`), RAG parser/chunker, and 30+ API routers.
3. **Current AI Layer (`backend/app/ai/` + `apps/web/src/app/api/lumo/lumoEngine.ts`):** Routes inference to hosted third-party providers (Groq, Gemini, Cloudflare Workers AI, OpenRouter, NVIDIA NIM) across multiple marketing tiers.
4. **Duplicate Root `app/` Directory:** Contains an older subset of `backend/app/` (`auth.py`, `system.py`, `tenant.py`, `jwt.py`, `passwords.py`).
5. **Research / Training Stubs (`backend/app/research/`, `services/ai-research/`):** Contains placeholder/synthetic training code and JSON-based checkpointing, not a real PyTorch foundation-model implementation.

---

## 2. Critical Defects Identified

| Defect Area | Affected Paths | Technical Finding | Remediation |
| :--- | :--- | :--- | :--- |
| **Synthetic Pretraining** | `services/ai-research/training/pretraining_pipeline.py`, `backend/app/research/trainer.py` | Computes synthetic/simulated loss instead of real PyTorch forward/backward passes on tokenized corpora. | **REPLACE** with `services/lumo-foundation/lumo_foundation/training/`. |
| **Non-Tensor Checkpoints** | `services/ai-research/training/checkpoint_manager.py` | Saves JSON-like metadata instead of real model weight tensors and optimizer/RNG states. | **REPLACE** with `safetensors` + atomic PyTorch state checkpointing + SHA-256 verification. |
| **External AI Inference Dependency** | `backend/app/ai/client.py`, `model_fallback_router.py`, `hybrid_router.py`, `model_hub.py`, `backend/app/config/models_config.json`, `apps/web/src/app/api/lumo/lumoEngine.ts` | Generates runtime answers using Groq, Gemini, Cloudflare, OpenRouter, and NVIDIA NIM APIs. | **REPLACE** active inference routing with first-party self-hosted `LumoInferenceEngine` adapter returning honest status codes when untrained. |
| **Multi-Model Registry Sprawl** | `backend/app/ai/registry.py`, `models_config.json`, `packages/types/src/index.ts` | Exposes 4+ model tiers and NVIDIA defaults rather than a single independent `lumo-pro` model. | **MODIFY** in Phase 9 to expose solely `lumo-pro` with truthful checkpoint/training state. |
| **Unrealistic Scale Specs** | `research/LUMO_MODEL_ARCHITECTURE.md`, `research/LUMO_TRAINING_STRATEGY.md` | Hardcodes 7B/14B model assumptions, 2,000-step warmup, and 32K sequence length without compute verification. | **REPLACE** with configurable `LumoProConfig` starting at ~52.18M baseline and hardware preflight checks. |
| **Duplicate Package Tree** | Root `app/` vs `backend/app/` | Duplicate auth/security/DB modules risk drift and accidental imports. | **DEPRECATE → REMOVE** after confirming zero references via `scripts/audit_repo.py`. |
| **Security & Secret Hygiene** | `.env*`, `backend/app/core/config.py`, `admin_models.py`, file upload routes | Must verify no hardcoded API keys/passwords exist in repo, isolate training directories from public routes, and block unauthenticated training triggers. | Audit with `scripts/audit_repo.py` and harden in Phase 10. |

---

## 3. File-by-File Action Classification Matrix

| Path / Module | Action | Rationale |
| :--- | :--- | :--- |
| `services/lumo-foundation/**` | **ADD** | Canonical independent PyTorch foundation model, tokenizer, data pipeline, pretraining, SFT, evaluation, and local inference package. |
| `data/` (`README.md`, `manifests/`, `raw/`, `processed/`, `tokenized/`, `evaluation/`) | **ADD** | Git-ignored local dataset storage and tracked manifest schema. |
| `artifacts/lumo-pro/` | **ADD** | Git-ignored tensor checkpoints, exports, manifests, and evaluation reports. |
| `backend/app/core/security/**`, `backend/app/security/**` | **KEEP** | Working JWT, password hashing, CSRF, rate limiting, and privacy vault logic. |
| `backend/app/db/**`, `backend/app/models/**`, `backend/app/repositories/**`, `backend/sql/master_schema.sql` | **KEEP** | Working PostgreSQL persistence and schema foundation. |
| `backend/app/services/auth_service.py`, `backend/app/api/routers/auth.py` | **KEEP** | Working user registration, login, and session management. |
| `backend/app/rag/{parser,chunker}.py`, `backend/app/memory/unified_pgvector_memory.py` | **MODIFY** | Keep local parsing/chunking/DB isolation; audit `embedder.py` to ensure zero hidden external embedding API calls. |
| `backend/app/ai/registry.py`, `backend/app/api/routers/ai.py`, `backend/app/api/routers/chat.py` | **MODIFY** | Rewire in Phase 9 to strictly expose `lumo-pro` via first-party LUMO inference adapter. |
| `backend/app/ai/client.py`, `model_fallback_router.py`, `hybrid_router.py`, `model_hub.py`, `backend/app/config/models_config.json` | **REPLACE** | Replace external third-party AI inference routing with internal LUMO inference engine client. |
| `backend/app/research/**`, `services/ai-research/training/**` | **REPLACE** | Replace synthetic training and JSON checkpoints with `services/lumo-foundation/`. |
| `apps/web/src/app/api/lumo/route.ts`, `lumoEngine.ts` | **MODIFY** | Remove direct external provider calls; proxy strictly to first-party LUMO backend API. |
| `apps/web/src/app/{login,register,profile,settings}/**`, `apps/web/src/components/chat/{Markdown,CodeBlock,MessageBubble,Composer}.tsx` | **KEEP** | Preserve existing frontend body; only update model status/selector to `lumo-pro` in Phase 9. |
| Root `app/**` | **DEPRECATE** | Legacy duplicate of `backend/app/`. Remove only after `scripts/audit_repo.py` confirms zero active imports. |
| `backend/requirements.txt` | **KEEP** | Keep FastAPI API dependencies lightweight; isolate PyTorch/CUDA training packages in `services/lumo-foundation/requirements-train.txt`. |

---

## 4. Mandatory Local Verification Before Destructive Actions

Run the following command in the repository root to inspect all 972 files (including truncated entries), map every external AI provider call, verify duplicate imports, and detect secret leaks:

```bash
python3 scripts/audit_repo.py --output docs/LUMO_LOCAL_AUDIT_SNAPSHOT.json
```

No file marked `DEPRECATE` or `REMOVE` may be deleted until its reference count in `LUMO_LOCAL_AUDIT_SNAPSHOT.json` is verified as `0`.
