```markdown
# LUMO Pro — Hardware, Storage & Dataset Requirements

- **Preflight Utility:** `python3 -m lumo_foundation.scripts.preflight`
- **Honesty Policy:** Hardware requirements are reported conservatively. Free cloud tiers and CPU-only machines cannot train a fluent foundation model; they are suitable only for architecture verification, tokenizer tests, dataset preparation on small corpora, and `tiny-cpu` end-to-end smoke runs.

---

## 1. Environment Separation

Keep serving and training environments strictly separated:

- **FastAPI Web Backend (`backend/requirements.txt`):** Lightweight API dependencies (FastAPI, SQLAlchemy, asyncpg, auth, rate limiting). Do **not** install CUDA/PyTorch here unless the same host explicitly runs local inference.
- **Foundation Training & Inference (`services/lumo-foundation/requirements-train.txt`):** Dedicated virtual environment with hardware-matched PyTorch (CPU or CUDA wheel), `safetensors`, `tokenizers`, `numpy`, `PyYAML`, `tqdm`, `pytest`, `ruff`.

---

## 2. Training Hardware Matrix (Realistic Targets)

| Target Profile | Parameters | Suggested Clean Corpus | Minimum Compute | RAM / Disk | Recommended Precision | Intended Purpose |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **`tiny-cpu`** | 0.92M | 10K–1M tokens | 2–4 vCPU (Codespaces / Laptop / Colab CPU) | 4–8 GB RAM / 2 GB disk | `fp32` | CI, unit tests, real gradient/checkpoint/inference pipeline verification. **Not for conversational fluency.** |
| **`50m` (Initial Baseline)** | 52.18M | 1B–2B tokens (~4–8 GB raw text) | 1× NVIDIA GPU (16–24 GB VRAM: T4 / L4 / RTX 3090 / 4090 / A10G) | 32 GB RAM / 50 GB SSD | `bf16` (Ampere+) or `fp16` (T4) + grad accum | First genuine independent LUMO Pro language baseline. |
| **`100m` (Stage 2)** | 100.68M | 2B–4B tokens (~10–20 GB raw text) | 1× 24–40 GB GPU (RTX 4090 / A100 40GB) or 2× 24 GB GPUs | 64 GB RAM / 100 GB NVMe | `bf16` + activation checkpointing | Stronger multilingual & coding baseline experiment. |
| **`500m` (Stage 3)** | 502.07M | 10B+ tokens (~40–80 GB raw text) | Multi-GPU (4–8× A100/H100 80GB) | 128+ GB RAM / 300+ GB NVMe | `bf16` + distributed training | Medium-scale research model (only when compute & dataset budget are secured). |

> **Note on 1B–14B Models:** Previous research docs referenced 7B/14B models. Those scales require dedicated multi-node GPU clusters, tens of terabytes of curated corpora, and significant compute budget. Do not attempt them without verified infrastructure.

---

## 3. Local Inference Hardware Requirements

| Model Preset | Weight Memory (FP32) | Weight Memory (BF16/FP16) | Minimum Serving Host |
| :--- | :---: | :---: | :--- |
| `tiny-cpu` (0.92M) | ~3.5 MB | ~1.75 MB | Any 2 vCPU / 2 GB RAM host |
| `50m` (52.18M) | ~199 MB | ~100 MB | 4 vCPU / 4 GB RAM (CPU) or 4 GB VRAM GPU (recommended for low-latency streaming) |
| `100m` (100.68M) | ~384 MB | ~192 MB | 8 vCPU / 8 GB RAM (CPU) or 6–8 GB VRAM GPU |
| `500m` (502.07M) | ~1.92 GB | ~0.96 GB | 8–16 GB VRAM GPU recommended |

---

## 4. Mandatory Preflight Command

Run before starting any training job to verify actual host hardware, disk headroom, and precision support:

```bash
python3 -m lumo_foundation.scripts.preflight \
  --preset 50m \
  --batch-size 4 \
  --seq-len 512 \
  --precision auto \
  --gradient-checkpointing
