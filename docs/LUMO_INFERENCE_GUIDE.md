# LUMO Pro — Self-Hosted Inference & Serving Guide

- **Engine Package:** `services/lumo-foundation/lumo_foundation/inference/`
- **Backend Adapter:** `backend/app/ai/lumo_adapter.py`
- **Public API Model ID:** `lumo-pro` (single official model)
- **Status:** **Implemented in source** — awaiting local test execution (`pytest services/lumo-foundation/tests/test_inference.py` and `backend/tests/test_lumo_pro_backend_integration.py`). **Requires a locally trained LUMO Pro checkpoint before serving real answers.**

---

## 1. Independence Guarantee

LUMO Pro inference runs **100% locally** from our own verified `safetensors` checkpoint and trained Byte-Level BPE tokenizer:

- Zero outbound calls to OpenAI, Gemini, Claude, Groq, OpenRouter, NVIDIA NIM, Cloudflare Workers AI, or Pollinations.
- Zero automatic downloads of third-party pretrained model weights.
- `tests/test_security.py` explicitly monkeypatches `socket.create_connection` to prove local inference executes completely offline.

---

## 2. Stable Internal Engine Interface (`LumoInferenceEngine`)

| Method | Behavior |
| :--- | :--- |
| `load_model(checkpoint_path, tokenizer_path)` | Verifies SHA-256 checksums, tensor finiteness, tokenizer/model vocab alignment, and host RAM/VRAM headroom before loading `model.safetensors`. |
| `unload_model()` | Drops references to weights/tokenizer, runs `gc.collect()`, clears CUDA cache when applicable, and updates status honestly. |
| `generate(prompt, messages, generation_config, cancel_event)` | Synchronous autoregressive generation returning `GenerationResult` (text, token counts, TTFT, latency, tokens/sec, finish reason). |
| `generate_stream(prompt, messages, generation_config, cancel_event)` | Yields UTF-8 safe incremental `StreamChunk` deltas with stop-sequence tail buffering (`StopSequenceBuffer`) so Devanagari/emoji characters and partial stop markers never break. |
| `get_model_status()` | Returns honest `ModelStatus` (`status_code`, `available`, `loaded`, `trained`, `checkpoint_step`, `device`, `detail`). |
| `get_model_metadata()` | Returns truthful `ModelMetadata` (`model_id`, `model_version`, `architecture`, `parameter_count`, `context_window`, `tokenizer_version`, `checkpoint_status`, `training_status`, `supported_capabilities`). |

---

## 3. Honest Status & Error Codes

LUMO Pro never fabricates responses when unavailable. Both the engine and FastAPI endpoints return structured status codes:

| Status Code | Meaning |
| :--- | :--- |
| `MODEL_READY` | Verified local checkpoint and tokenizer are loaded and ready to serve. |
| `MODEL_NOT_CONFIGURED` | `LUMO_PRO_CHECKPOINT_PATH` is unset. |
| `MODEL_CHECKPOINT_NOT_FOUND` | Configured checkpoint or tokenizer directory does not exist on disk. |
| `MODEL_NOT_TRAINED` | Directory contains an untrained step-0 initialization (`init_manifest.json` or `global_step <= 0`). |
| `MODEL_CHECKPOINT_CORRUPTED` | SHA-256 checksum mismatch, missing/extra keys, tokenizer hash mismatch, or `NaN`/`Inf` weights detected. |
| `INFERENCE_SERVER_UNAVAILABLE` | Model is unloaded, PyTorch/foundation runtime is absent, device/dtype is unsupported, or memory headroom is insufficient. |

---

## 4. Decoding Parameters (`GenerationConfig`)

- `max_new_tokens` (clamped safely to remaining `max_position_embeddings - prompt_len`)
- `temperature` (`0.0` enables deterministic greedy decoding)
- `top_k`, `top_p` (nucleus truncation keeping at least 1 token)
- `repetition_penalty` (CTRL-style penalty `>= 1.0`)
- `stop_sequences` (string stop markers buffered cleanly during streaming)
- `use_kv_cache` (`False` = verified baseline full-forward decoding; `True` = parity-tested KV-cached decoding)
- `timeout_sec` and `threading.Event` cancellation

---

## 5. Local CLI Chat & API Serving

### Interactive Local CLI Chat
```bash
python3 -m lumo_foundation.scripts.chat \
  --checkpoint artifacts/lumo-pro/exports/lumo-pro-v1 \
  --device auto \
  --max-new-tokens 160 \
  --temperature 0.7
