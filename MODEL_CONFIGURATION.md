# LUMO AI — Official Four-Model Configuration

**Product:** LUMO AI / LUMO CHAT (*Intelligence Without Limits.*)  
**Organization:** ProjectX Hub (`https://projectxhub.in`)  
**Founder & Owner:** Prince Verma  

## 1. Authoritative Model Profiles

All four official LUMO model profiles are defined in `backend/app/ai/registry.py` and `packages/types/src/index.ts` (`LUMO_OFFICIAL_MODELS`).

| Order | Profile ID | Display Name | Max Output Tokens | Target Lines | Context Window | Allowed Thinking | Open-Weight Checkpoint | Hardware Requirement |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `lumo-lite` | ⚡ LUMO Lite | `512` | `~60` | `32,768` | `FAST` | `Qwen/Qwen2.5-7B-Instruct` | 1x 16GB VRAM GPU (L4 / T4) |
| 2 | `lumo-pro` | ✦ LUMO Pro | `4,096` | `~1,500` | `65,536` | `FAST`, `STANDARD`, `HIGH` | `Qwen/Qwen2.5-14B-Instruct` | 1x 24GB VRAM GPU (A10G / L4) |
| 3 | `lumo-pro-ultra` | 🚀 LUMO Pro Ultra | `16,384` | `~5,000` | `131,072` | `STANDARD`, `HIGH` | `Qwen/Qwen2.5-72B-Instruct` | 2x 80GB VRAM GPU (A100 / H100) |
| 4 | `lumo-argon-ultra` | 🔥 LUMO Argon Ultra | `32,768` / window (multi-chunk) | `14,500+` | `131,072` | `HIGH` | `Qwen/Qwen2.5-72B-Instruct` | 2x–4x 80GB VRAM GPU (A100 / H100) |

## 2. Checkpoint Disclosure & Validation Rules

1. **Honest Checkpoint Disclosure:** `🚀 LUMO Pro Ultra` and `🔥 LUMO Argon Ultra` share the `Qwen/Qwen2.5-72B-Instruct` checkpoint with distinct token budgets (`16,384` vs `32,768` per window + multi-chunk continuation via `LongFormSessionManager`).
2. **Strict Unknown-Model Rejection:** Requests for unknown model IDs raise `ValueError` (`HTTP 422`) and never silently fall back to `lumo-argon-ultra`.
3. **Honest Health Status:** Profiles report `READY` only when `LUMO_INFERENCE_BASE_URL` responds healthy (`/health` or `/v1/models`). Otherwise they report `MODEL NOT CONFIGURED` / `BLOCKED`.
4. **Zero Third-Party Inference APIs:** Runtime inference uses only self-hosted `vLLM`, `llama.cpp`, or `Ollama`.
