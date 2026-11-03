# LUMO Pretraining, SFT, and Post-Training Alignment Strategy

**Reference Implementation:** `services/ai-research/training/`

## 1. Four-Stage Training Pipeline
1. **Stage 1 — Foundation Pretraining (`pretraining_pipeline.py`):**
   - **Schedule**: Linear warmup (2,000 steps) to peak LR $3 \times 10^{-4}$ followed by cosine decay to $3 \times 10^{-5}$.
   - **Stabilization**: Decoupled AdamW ($\beta_1=0.9, \beta_2=0.95, \lambda=0.1$), global gradient norm clipping ($1.0$), and PaLM z-loss regularization ($10^{-4} \log^2 Z$).
   - **Curriculum Pacing (`curriculum_learning.py`)**: Progressive sequence length expansion (`512 -> 2048 -> 8192 -> 32768`) governed by root-competence $c(t) = \min\left(1, \sqrt{t\frac{1-c_0^2}{T} + c_0^2}\right)$.
2. **Stage 2 — Long-Context & Code Mid-Training (`dataset_builder.py`):**
   - Zero-pad concatenated sequence packing with document attention-mask isolation and RoPE $\theta$ scaling from $10,000 \rightarrow 500,000$.
3. **Stage 3 — Masked Instruction Tuning with NEFTune (`instruction_tuner.py`):**
   - Multi-turn ChatML formatting where system/user prompt tokens are masked with `IGNORE_INDEX = -100`.
   - NEFTune uniform noise $\mathcal{U}\left(-\frac{\alpha}{\sqrt{Ld}}, \frac{\alpha}{\sqrt{Ld}}\right)$ ($\alpha=5.0$) injected into input embeddings to prevent overfitting.
4. **Stage 4 — DoRA + Reference-Free SimPO / ORPO Alignment (`fine_tuning_engine.py`):**
   - **Weight-Decomposed LoRA (DoRA)**: Decouples magnitude vector $m$ from directional low-rank updates $W_0 + \frac{\alpha}{r}BA$.
   - **SimPO Loss**: $\mathcal{L}_{\text{SimPO}} = -\log \sigma\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l|x) - \gamma\right)$, eliminating reference model GPU memory overhead.

## 2. 3D Distributed Parallelism (`distributed_training.py`)
Combines FSDP ZeRO-3 full parameter/gradient/optimizer sharding across Data Parallel ranks with intra-node NVLink Tensor Parallelism (`TP=2`) and Activation Checkpointing.
