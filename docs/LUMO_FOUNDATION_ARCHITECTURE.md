# LUMO Pro — Foundation Model Architecture

- **Model ID:** `lumo-pro`
- **Architecture Version:** `lumo-pro-v1`
- **Owner:** Prince Verma | **Organization:** ProjectX Hub (`https://projectxhub.in`)
- **Implementation Status:** **Implemented in source (`services/lumo-foundation/lumo_foundation/model/`)** — awaiting local terminal test execution (`pytest services/lumo-foundation/tests/test_model.py test_attention.py`). **Not yet pretrained on a production corpus.**

---

## 1. Three-Layer System Separation

LUMO Pro separates concerns so the foundation model can be trained, upgraded, and versioned without rewriting the web UI or database:

1. **BRAIN (`services/lumo-foundation/` + `artifacts/lumo-pro/`):** Independent PyTorch decoder-only Transformer, Byte-Level BPE tokenizer, dataset engineering, pretraining, SFT/DPO post-training, held-out evaluation, and local inference engine. Zero external third-party AI inference APIs.
2. **MEMORY (`backend/app/db/`, `backend/app/models/`, `backend/app/memory/`, `backend/app/rag/`):** PostgreSQL conversation history, tenant/user-isolated memories, uploaded document chunks, and optional self-hosted embeddings. Private user memories are never silently baked into model weights.
3. **BODY (`backend/app/api/`, `apps/web/`):** FastAPI authentication, rate limiting, quotas, SSE streaming endpoints, and Next.js workspace UI connecting strictly to the single official `lumo-pro` model.

---

## 2. Neural Network Design (`LumoProForCausalLM`)

LUMO Pro is a bias-free, pre-normalization **decoder-only causal Transformer** initialized from scratch (random normal weights with depth-scaled residual projections):

```text
input_ids (B, S)
  └─► Token Embedding (vocab_size × hidden_size) + Optional Dropout
  └─► N × LumoTransformerBlock:
        ├─► RMSNorm (fp32 variance accumulation)
        ├─► LumoGroupedQueryAttention (Q/K/V proj + RoPE + Causal/Padding/Doc Mask + SDPA + O proj)
        ├─► Residual Add
        ├─► RMSNorm
        ├─► LumoSwiGLUMLP: W_down(SiLU(W_gate(x)) * W_up(x))
        └─► Residual Add
  └─► Final RMSNorm
  └─► LM Head (weight-tied to Token Embedding when tie_word_embeddings=True)
  └─► Shifted Next-Token Cross-Entropy Loss (ignore_index = -100)
