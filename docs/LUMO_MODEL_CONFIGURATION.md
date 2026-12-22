
* **VALIDATION:** Confirm file exists at `docs/LUMO_FOUNDATION_ARCHITECTURE.md`.
* **INTEGRATION:** Part 19 architectural reference documentation.

---

### FILE: `docs/LUMO_MODEL_CONFIGURATION.md`
* **ACTION:** ADD
* **PURPOSE:** Documents `LumoProConfig` parameters, invariants, experimental scaling presets (`tiny-cpu`, `50m`, `100m`, `500m`), exact analytical parameter counts, and weight memory footprints without making unverified frontier claims.
* **DEPENDENCIES:** `services/lumo-foundation/lumo_foundation/model/config.py`.
* **COMPLETE CODE:**

```markdown
# LUMO Pro — Model Configuration & Scaling Presets

- **Canonical Config Class:** `lumo_foundation.model.config.LumoProConfig`
- **Status:** **Implemented in source** — awaiting local test execution.

---

## 1. Experimental Scaling Presets

LUMO Pro scales strictly through validated configuration without rewriting architecture code. These are **experimental research targets**, not guarantees of downstream intelligence:

| Field | `tiny-cpu` (CI / Unit Tests) | `50m` (Initial Baseline) | `100m` (Stage 2) | `500m` (Stage 3) |
| :--- | :---: | :---: | :---: | :---: |
| `vocab_size` | `4,096` | `32,768` | `32,768` | `32,768` |
| `hidden_size` | `128` | `512` | `768` | `1,280` |
| `intermediate_size` | `384` | `1,408` | `2,048` | `3,584` |
| `num_hidden_layers` | `2` | `12` | `12` | `26` |
| `num_attention_heads` | `4` | `8` | `12` | `20` |
| `num_key_value_heads` | `2` | `4` | `4` | `4` |
| `head_dim` | `32` | `64` | `64` | `64` |
| `max_position_embeddings` | `256` | `2,048` | `2,048` | `4,096` |
| `tie_word_embeddings` | `True` | `True` | `True` | `True` |
| **Exact Parameters** | **918,144** | **52,179,456** | **100,682,496** | **502,073,600** |
| **Weights (FP32 / BF16)** | 3.5 MB / 1.75 MB | 199 MB / 100 MB | 384 MB / 192 MB | 1,915 MB / 958 MB |
| **AdamW State (FP32, excl. activations)** | 14.0 MB | 796 MB | 1,536 MB | 7,661 MB |

> **Important:** 1B+ configurations are intentionally omitted from default presets until verified multi-GPU compute, storage, and multi-billion-token licensed datasets are provisioned.

---

## 2. Mandatory Configuration Invariants

`LumoProConfig.validate()` raises `ValueError` immediately if any invariant is violated:

1. `vocab_size` MUST exactly match the trained LUMO tokenizer (`LumoTokenizer.validate_model_compatibility()`).
2. `head_dim` MUST be a positive even integer (required for RoPE pair rotation).
3. `num_attention_heads % num_key_value_heads == 0` (required for Grouped-Query Attention).
4. `pad_token_id` (`0`), `bos_token_id` (`1`), and `eos_token_id` (`2`) MUST match the tokenizer special token map and lie within `[0, vocab_size)`.
5. `rope_theta > 1.0`, `rms_norm_eps > 0.0`, `dropout` and `attention_dropout` in `[0.0, 1.0)`.

---

## 3. Serialization & Config Hashing

Every `LumoProConfig` supports JSON/YAML save/load (`cfg.save(...)`, `LumoProConfig.load(...)`) and deterministic SHA-256 hashing (`cfg.config_hash()`), which is stored inside every checkpoint manifest to prevent loading mismatched architectures.
