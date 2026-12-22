```markdown
# LUMO Pro — Pretraining & Post-Training Guide

- **Pretraining Engine:** `services/lumo-foundation/lumo_foundation/training/`
- **Post-Training Engine (Separate):** `services/lumo-foundation/lumo_foundation/post_training/`
- **Status:** **Implemented in source** — awaiting local test execution (`test_training.py`, `test_post_training.py`). **No GPU foundation training run has been executed yet.**

---

## 1. Environment Installation (Separated From FastAPI Production Dependencies)

Never install heavy PyTorch/CUDA packages into `backend/requirements.txt`. Create a dedicated virtual environment for `services/lumo-foundation/`:

```bash
python3 -m venv .venv-lumo-train
source .venv-lumo-train/bin/activate

# Option A: CPU development & tiny-cpu verification
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

# Option B: NVIDIA CUDA 12.1 training host
# pip install torch --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

pip install -r services/lumo-foundation/requirements-train.txt
pip install -e "services/lumo-foundation[dev]"
