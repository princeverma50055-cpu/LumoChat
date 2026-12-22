# LUMO Pro — Security Architecture, Privacy & Threat Model

- **Project:** LUMO Pro Independent Foundation Model
- **Owner:** Prince Verma | **Organization:** ProjectX Hub (`https://projectxhub.in`)
- **Classification:** Mandatory Production Engineering Control Document

---

## 1. Architectural Trust Boundaries

LUMO Pro enforces strict isolation across three independent layers:

| Layer | Components | Trust Level | Security Boundary |
| :--- | :--- | :--- | :--- |
| **BODY (Web & API)** | `apps/web/` (Next.js), `backend/app/api/` (FastAPI) | Public-facing / Authenticated | Validates auth, CSRF, rate limits, request size limits, and input schemas. Never stores model weights, never exposes `data/` or `artifacts/` paths, never triggers training jobs from unauthenticated requests. |
| **MEMORY (User Data)** | PostgreSQL, pgvector (`unified_pgvector_memory.py`), RAG parser/chunker | Tenant & User Isolated | Strictly isolated per `tenant_id` and `user_id`. Private user conversations and uploaded files are NEVER mixed into foundation-model weights without explicit consent and provenance governance. |
| **BRAIN (Foundation Model)** | `services/lumo-foundation/`, `artifacts/lumo-pro/` | Internal Compute Only | Loads only SHA-256 verified `safetensors` checkpoints via `LumoInferenceEngine`. Zero outbound calls to external third-party AI inference APIs. |

---

## 2. Threat Model & Mitigations

| Threat | Attack Vector | Implemented Control | Status |
| :--- | :--- | :--- | :--- |
| **T1: Pickle Deserialization RCE** | Malicious `.pt`/`.ckpt` checkpoint executing arbitrary Python on `torch.load()` | Model weights use `safetensors` exclusively (zero pickle). `training_state.pt` is loaded ONLY after SHA-256 verification and strictly with `torch.load(..., weights_only=True)`. RNG states are stored as pure JSON (`rng_state.json`). | **Implemented & Tested** |
| **T2: Silent External AI Data Leakage** | Misconfigured route sending private user prompts to OpenAI, Gemini, Groq, OpenRouter, NVIDIA NIM, or Cloudflare | `FORBIDDEN_EXTERNAL_AI_HOSTS` enforced in `registry.py`, `model_fallback_router.py`, `rag/embedder.py`, and `lumo_foundation/utils/security.py`. Missing local checkpoints return honest `MODEL_NOT_*` status codes instead of falling back externally. | **Implemented & Tested** |
| **T3: Unauthorized Training / Compute Exhaustion** | Untrusted web user triggering GPU training or runaway steps/batch sizes | `authorize_training_job()` requires `LUMO_TRAINING_ENABLED=true`, `owner`/`admin` role, constant-time `hmac.compare_digest` token validation, and hard caps on `max_steps`, `max_batch_size`, `max_seq_len`, and `max_parameters`. | **Implemented & Tested** |
| **T4: Arbitrary Code Execution via Uploads** | User uploading `.py`, `.sh`, `.pkl`, `.js`, or `.svg` files to chat/RAG | `validate_upload_metadata()` enforces strict extension allowlist (`.txt`, `.md`, `.json`, `.jsonl`, `.csv`, `.pdf`), rejects `.py`/pickle/executables, and enforces byte-size limits. Uploaded Python files are never executed; Phase 7 coding evaluation uses static `ast.parse()` only. | **Implemented & Tested** |
| **T5: Path Traversal & Training Data Exposure** | `../../data/raw/corpus.jsonl` or symlink escape in API file handlers | `resolve_safe_path()` blocks null bytes, `..` escapes, symlinks, and private directories (`raw`, `processed`, `tokenized`, `checkpoints`, `runs`, `.env`, `.git`). | **Implemented & Tested** |
| **T6: SSRF to Cloud Metadata / Internal Services** | Crafted URLs targeting `169.254.169.254` or `metadata.google.internal` | `assert_no_external_ai_provider_url()` blocks link-local/multicast/unspecified IPs, cloud metadata hostnames, and non-HTTP(S) schemes (complementing `backend/app/net/safe_fetch.py`). | **Implemented & Tested** |
| **T7: Secret Leakage in Logs & Git** | API keys, JWTs, or DB passwords printed in exception traces or committed | `SecretRedactingLogFilter` & `redact_secrets_from_text()` scrub tokens/passwords before writing logs; `scripts/audit_repo.py` scans for accidental hardcoded secrets; `data/.gitignore` and `artifacts/lumo-pro/.gitignore` keep private data/weights out of Git. | **Implemented & Tested** |
| **T8: PII Contamination in Training Corpora** | Personal emails, phone numbers, Aadhaar, PAN, credit cards, or IPs inside pretraining text | Phase 3 `clean.py` runs deterministic PII + Luhn card + API secret redaction (`[REDACTED_*]`) before tokenization and records redaction counts in processed records. | **Implemented & Tested** |

---

## 3. Secret Management & Production Deployment Rules

1. **Never commit `.env`, real secrets, private datasets, or model weights to Git.** Use `.env.lumo.example` as the sole tracked template.
2. Generate `JWT_SECRET_KEY` and `CSRF_SECRET_KEY` with at least 32 cryptographically random bytes (`python3 -c "import secrets; print(secrets.token_hex(32))"`).
3. Run `validate_production_env()` at startup in `ENVIRONMENT=production`; fail closed if any weak secret, disabled checksum check, or external AI provider key is detected.
4. Isolate training compute hosts from public internet ingress. Export inference-only `safetensors` bundles (`scripts/export_model.py`) and copy them read-only to the inference host.
5. Keep `backend/requirements.txt` (FastAPI serving) strictly separate from `services/lumo-foundation/requirements-train.txt` (PyTorch/CUDA training).

---

## 4. Dependency Vulnerability Review Procedure

Run the following checks before every production release (requires network access in CI or local dev):

```bash
# Python dependency audit (backend & foundation package)
pip install pip-audit
pip-audit -r backend/requirements.txt
pip-audit -r services/lumo-foundation/requirements-train.txt

# Web frontend dependency audit
npm audit --workspace=@lumo/web --audit-level=high

# Static external-provider & secret scan
python3 scripts/audit_repo.py --output docs/LUMO_LOCAL_AUDIT_SNAPSHOT.json
