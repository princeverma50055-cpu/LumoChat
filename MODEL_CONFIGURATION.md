# LUMO Self-Hosted Model Configuration

LUMO routes all inference strictly to self-hosted OpenAI-compatible runtimes (`vLLM`, `llama.cpp`, or local `Ollama`).

## Environment Variables

- `LUMO_INFERENCE_BACKEND`: `vllm`, `llama.cpp`, or `ollama`
- `LUMO_INFERENCE_BASE_URL`: Base URL of your self-hosted inference server (e.g. `http://vllm:8001/v1`)
- `LUMO_DEFAULT_MODEL_ID`: Served model name exposed by your runtime
- `LUMO_EMBEDDING_URL`: Dedicated self-hosted embedding service (e.g. `text-embeddings-inference` serving `BAAI/bge-m3`)
- `LUMO_IMAGE_GEN_URL`: Optional self-hosted Stable Diffusion WebUI / LocalAI / FLUX endpoint

## Hardware Sizing Guide

| Profile | Recommended Open-Weight Class | Context |
| :--- | :--- | :--- |
| `lumo-lite` | 3B–7B quantized (Q4/AWQ) | 32K |
| `lumo-pro` | 7B–14B Instruct | 64K |
| `lumo-pro-ultra` | 32B Instruct / Reasoning | 128K |
| `lumo-argon-ultra` | 70B+ Instruct / Reasoning | 128K |
