# LUMO CHAT — SECURITY & PRIVACY AUDIT

## 1. Non-Negotiable Security Controls
1. **Zero External AI Providers (Rule 16):** Outbound inference requests are strictly restricted to configured self-hosted endpoints (`llama.cpp`, `vLLM`, local `Ollama`). External API domains (`api.openai.com`, `generativelanguage.googleapis.com`, `api.anthropic.com`, `api.groq.com`, `openrouter.ai`, `api.together.xyz`) are explicitly blocked in `backend/app/ai/client.py`.
2. **Defense-in-Depth AI Security Pipeline (Section 10):**
   - **Pre-Inference:** `prompt_injection_detector.py`, `jailbreak_detector.py`, `pii_detector.py`, `privacy_filter.py`, `model_abuse_detector.py`, and `permission_validator.py`.
   - **Post-Inference:** `output_guardrails.py`, `hallucination_detector.py`, `toxic_content_filter.py`, `data_leakage_detector.py`, and `safety_evaluator.py`.
3. **API Key Security (Section 13):**
   - Keys use prefixes `lumo_live_` and `lumo_test_` generated via `secrets.token_urlsafe(32)`.
   - Only SHA-256 key hashes and short prefixes are stored in PostgreSQL. Raw secrets are returned exactly once at creation time.
4. **Memory Privacy & Training Isolation (Rules 14 & Section 5):**
   - Persistent memory creation requires explicit user consent (`memory_enabled=True`) verified by `memory_privacy.py`.
   - Users can inspect, edit, delete, or completely disable memory at any time.
   - `dataset_builder.py` and `fine_tuning_engine.py` enforce `allow_private_conversations=False` by default so private user chats and memories are never ingested into training pipelines.
5. **Tool & Code Sandbox Isolation (Section 8 & 10):**
   - Sensitive or irreversible agent tools require explicit human approval via `human_approval.py` and scope validation via `permission_validator.py`.
   - Code execution in `backend/app/code/sandbox.py` enforces strict execution timeouts, AST validation blocking dangerous imports (`os`, `subprocess`, `socket`, `shutil`, `sys`), and subprocess resource isolation.
