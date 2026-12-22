```markdown
# Model Card — LUMO Pro (`lumo-pro`)

## 1. Model Details

- **Model Name / ID:** LUMO Pro (`lumo-pro`)
- **Architecture Version:** `lumo-pro-v1` (Decoder-Only Causal Transformer: RMSNorm, RoPE, Grouped-Query Attention, SwiGLU)
- **Owner & Developer:** Prince Verma — ProjectX Hub (`https://projectxhub.in`)
- **Initialization Policy:** 100% from-scratch random weight initialization (`initialize_lumo_weights`). Zero third-party pretrained foundation checkpoints are imported or renamed.
- **Tokenizer:** Independent Byte-Level BPE (`lumo-bpe-v1`, `lumo-chat-v1`) trained from scratch on approved multilingual/code corpora.
- **Current Release Status:** **`NOT_TRAINED_FOR_PRODUCTION` / `ENGINEERING_PIPELINE_IMPLEMENTED`**
  - The complete model architecture, tokenizer trainer, dataset pipeline, pretraining loop, atomic `safetensors` checkpoint manager, SFT/DPO post-training pipeline, evaluation framework, local inference engine, and backend integration are implemented in source.
  - **No large-scale GPU pretraining run or production release qualification has been completed yet.**

---

## 2. Intended Use & Out-of-Scope Uses

### Intended Use (Once Trained & Release-Gated)
- Self-hosted text generation and conversational assistance in English, Hindi, Hinglish, and introductory technical/coding domains via first-party LUMO infrastructure.
- Reproducible foundation-model research and educational engineering at ProjectX Hub.

### Out-of-Scope / Prohibited Uses
- High-stakes medical, legal, or financial decision-making without qualified human oversight.
- Generating harmful, illegal, abusive, or deceptive content.
- Presenting untrained or tiny-CPU smoke checkpoints as capable production AI systems.
- Claiming unverified capabilities (such as native Vision, Audio/Voice, or frontier-grade reasoning) unless independently trained, tested, and documented.

---

## 3. Training Data & Governance

- **Provenance Requirement:** All pretraining and post-training datasets must declare source origin, explicit permissible license, permission status (`approved` or `explicit_review_approved` with reviewer), language, category, and SHA-256 content hash.
- **Privacy & Safety Filtering:** Automated PII redaction (emails, phone numbers, PAN, Aadhaar-like IDs, Luhn-validated cards, IPv4, API secrets), spam/unsafe filtering, exact + MinHash LSH near-deduplication, and held-out evaluation contamination blocking.
- **Synthetic Data Rule:** Outputs from third-party AI models are rejected for SFT/DPO unless explicit rights, reviewer identity, and a `synthetic_policy_approval_id` are recorded.
- **User Memory Separation:** End-user conversations and RAG documents reside in PostgreSQL (`MEMORY` layer) and are strictly isolated from model weights (`BRAIN` layer).

---

## 4. Evaluation Results

| Metric | Current Value | Notes |
| :--- | :--- | :--- |
| Held-Out Perplexity | **Not yet measured on production checkpoint** | Requires approved corpus + GPU pretraining + `scripts/evaluate.py`. |
| Top-1 / Top-5 Token Accuracy | **Not yet measured on production checkpoint** | Reported directly by `evaluation/metrics.py` once trained. |
| 10-Category Task Benchmark | **Not yet measured on production checkpoint** | Never fabricate scores before executing real evaluation. |
| Release Gate Verdict | **`BLOCKED`** | Remains `BLOCKED` until all quantitative safety and quality gates pass. |

---

## 5. Known Limitations & Risks

1. **Compute & Scale Constraints:** An initial 50M-parameter model trained on ~1–2B tokens will have limited world knowledge, reasoning depth, and coding reliability compared to multi-billion-parameter frontier models.
2. **Hallucination Risk:** Like all autoregressive language models, LUMO Pro can produce plausible-sounding incorrect statements and must be evaluated on abstention benchmarks.
3. **Multilingual Variance:** Quality in Hindi, Hinglish, and other Indian languages directly depends on the balance and cleanliness of the supplied licensed training corpora.
4. **Safety Limits:** Automated safety refusal checks in Phase 7 are baseline screens and require continuous human evaluation prior to public release.
