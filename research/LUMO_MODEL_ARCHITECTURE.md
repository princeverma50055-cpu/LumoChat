# LUMO Foundation Model Architecture Specification

**Owner:** Prince Verma | ProjectX Hub (`https://projectxhub.in`)  
**Model Family:** `LUMO-1` (`LUMO-1-7B-Base`, `LUMO-1-7B-Instruct`, `LUMO-1-Coder-14B`, `LUMO-1-Vision-7B`)

## 1. Architectural Topology
The LUMO-1 decoder-only causal Transformer is engineered for high-throughput reasoning, 32K–128K long-context stability, and low KV-cache memory footprint on self-hosted NVIDIA GPUs.

| Hyperparameter | `LUMO-1-7B` | `LUMO-1-Coder-14B` | `LUMO-1-Vision-7B` |
|---|---|---|---|
| **Hidden Dimension ($d_{\text{model}}$)** | 4,096 | 5,120 | 4,096 (+1,152 ViT) |
| **SwiGLU Intermediate Size ($d_{\text{ffn}}$)** | 14,336 | 13,824 | 14,336 |
| **Transformer Layers ($L$)** | 32 | 40 | 32 (+24 ViT blocks) |
| **Query Attention Heads ($H_Q$)** | 32 | 40 | 32 |
| **Key/Value Heads ($H_{KV}$ — GQA)** | 8 (4:1 ratio) | 8 (5:1 ratio) | 8 (4:1 ratio) |
| **Head Dimension ($d_{\text{head}}$)** | 128 | 128 | 128 |
| **Vocabulary Size ($|V|$)** | 128,256 | 128,256 | 128,256 |
| **RoPE Base Frequency ($\theta$)** | 500,000.0 | 1,000,000.0 | 3D-RoPE (500,000.0) |
| **Normalization** | Pre-RMSNorm ($\epsilon = 10^{-5}$) | Pre-RMSNorm ($\epsilon = 10^{-5}$) | Pre-RMSNorm ($\epsilon = 10^{-5}$) |

## 2. Core Mathematical Formulations
1. **Pre-Layer Root Mean Square Normalization (RMSNorm):**
   $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma$$
2. **Grouped-Query Attention (GQA) with KV Broadcasting:**
   Reduces KV-cache memory footprint by $4\times$–$5\times$ during long-context decoding by sharing each Key/Value head across $G = H_Q / H_{KV}$ query heads.
3. **High-Frequency Extended Rotary Position Embedding (RoPE / 3D-RoPE):**
   Rotates query and key pairs $(x_{2i}, x_{2i+1})$ by angle $m \cdot \theta^{-2i / d_{\text{head}}}$. For multimodal inputs, head dimensions are partitioned across $(t, h, w)$ temporal and spatial axes.
4. **SwiGLU Feed-Forward Network:**
   $$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}\right) W_{\text{down}}$$
