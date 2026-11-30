from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import ipaddress
import logging
import math
import os
import re
import time
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse
import uuid

import httpx

from app.ai.client import ai_client

logger = logging.getLogger("lumo.ai.model_hub")

QuantFormat = Literal["FP16", "Q8_0", "Q4_K_M", "AWQ_4BIT", "IQ3_XXS"]
DeployTarget = Literal["vllm_docker", "llama_cpp", "ollama", "lumo_env"]
BackendEngine = Literal["vllm", "llamacpp", "ollama", "openai_compat"]

_QUANT_BITS: Dict[QuantFormat, float] = {
    "FP16": 16.0,
    "Q8_0": 8.5,
    "Q4_K_M": 4.85,
    "AWQ_4BIT": 4.35,
    "IQ3_XXS": 3.45,
}

_BLOCKED_METADATA_HOSTS = {
    "169.254.169.254",
    "metadata.google.internal",
    "0.0.0.0",
}


def validate_inference_node_url(raw_url: str) -> str:
    """
    Validates self-hosted inference node URLs.
    Allows http/https public endpoints and private LAN/localhost GPU nodes,
    while strictly blocking cloud metadata endpoints (169.254.169.254).
    """
    url = (raw_url or "").strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Node URL must start with http:// or https://")
    host = (parsed.hostname or "").lower().strip()
    if not host or host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked invalid or metadata host: {host or 'empty'}")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast:
            raise ValueError(f"Blocked link-local/multicast IP: {host}")
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise
    return url


@dataclass(frozen=True)
class OpenWeightsModelSpec:
    id: str
    name: str
    hf_repo: str
    ollama_tag: str
    lumo_profile: str  # lumo-lite | lumo-pro | lumo-pro-ultra | lumo-max
    params_b: float
    num_layers: int
    kv_heads: int
    head_dim: int
    max_context: int
    category: str
    highlights: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "hf_repo": self.hf_repo,
            "ollama_tag": self.ollama_tag,
            "lumo_profile": self.lumo_profile,
            "params_b": self.params_b,
            "num_layers": self.num_layers,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "max_context": self.max_context,
            "category": self.category,
            "highlights": self.highlights,
        }


CURATED_MODEL_CATALOG: Dict[str, OpenWeightsModelSpec] = {
    "qwen2.5-7b": OpenWeightsModelSpec(
        id="qwen2.5-7b",
        name="Qwen 2.5 7B Instruct",
        hf_repo="Qwen/Qwen2.5-7B-Instruct",
        ollama_tag="qwen2.5:7b-instruct",
        lumo_profile="lumo-lite",
        params_b=7.6,
        num_layers=28,
        kv_heads=4,
        head_dim=128,
        max_context=131072,
        category="Fast General & Hinglish",
        highlights="Ultra-low TTFT, multilingual English/Hindi, ideal for single 8GB-16GB GPU.",
    ),
    "gemma-2-9b": OpenWeightsModelSpec(
        id="gemma-2-9b",
        name="Gemma 2 9B Instruct",
        hf_repo="google/gemma-2-9b-it",
        ollama_tag="gemma2:9b",
        lumo_profile="lumo-lite",
        params_b=9.2,
        num_layers=42,
        kv_heads=8,
        head_dim=256,
        max_context=8192,
        category="Fast Reasoning & Writing",
        highlights="Punches above weight class in creative writing and structured Q&A.",
    ),
    "qwen2.5-coder-14b": OpenWeightsModelSpec(
        id="qwen2.5-coder-14b",
        name="Qwen 2.5 Coder 14B Instruct",
        hf_repo="Qwen/Qwen2.5-Coder-14B-Instruct",
        ollama_tag="qwen2.5-coder:14b",
        lumo_profile="lumo-pro",
        params_b=14.7,
        num_layers=48,
        kv_heads=8,
        head_dim=128,
        max_context=131072,
        category="Full-Stack Coding",
        highlights="Top-tier TypeScript, Python, FastAPI & SQL code generation on a single 24GB GPU.",
    ),
    "deepseek-r1-14b": OpenWeightsModelSpec(
        id="deepseek-r1-14b",
        name="DeepSeek-R1 Distill Qwen 14B",
        hf_repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        ollama_tag="deepseek-r1:14b",
        lumo_profile="lumo-pro",
        params_b=14.7,
        num_layers=48,
        kv_heads=8,
        head_dim=128,
        max_context=65536,
        category="Chain-of-Thought Reasoning",
        highlights="Deep step-by-step math, logic, and debugging with <think> reasoning traces.",
    ),
    "qwen2.5-coder-32b": OpenWeightsModelSpec(
        id="qwen2.5-coder-32b",
        name="Qwen 2.5 Coder 32B Instruct",
        hf_repo="Qwen/Qwen2.5-Coder-32B-Instruct",
        ollama_tag="qwen2.5-coder:32b",
        lumo_profile="lumo-pro-ultra",
        params_b=32.5,
        num_layers=64,
        kv_heads=8,
        head_dim=128,
        max_context=131072,
        category="Principal Software Engineering",
        highlights="Near-frontier code architecture, repo-wide audits, and PR patch synthesis.",
    ),
    "deepseek-r1-32b": OpenWeightsModelSpec(
        id="deepseek-r1-32b",
        name="DeepSeek-R1 Distill Qwen 32B",
        hf_repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        ollama_tag="deepseek-r1:32b",
        lumo_profile="lumo-pro-ultra",
        params_b=32.5,
        num_layers=64,
        kv_heads=8,
        head_dim=128,
        max_context=131072,
        category="Deep Research & Council",
        highlights="Flagship reasoning model for Multi-Agent Council and Deep Research synthesis.",
    ),
    "llama-3.3-70b": OpenWeightsModelSpec(
        id="llama-3.3-70b",
        name="Llama 3.3 70B Instruct",
        hf_repo="meta-llama/Llama-3.3-70B-Instruct",
        ollama_tag="llama3.3:70b",
        lumo_profile="lumo-max",
        params_b=70.6,
        num_layers=80,
        kv_heads=8,
        head_dim=128,
        max_context=131072,
        category="Frontier Flagship",
        highlights="Enterprise-grade instruction following, long-form generation, and tool calling.",
    ),
    "qwen2.5-72b": OpenWeightsModelSpec(
        id="qwen2.5-72b",
        name="Qwen 2.5 72B Instruct",
        hf_repo="Qwen/Qwen2.5-72B-Instruct",
        ollama_tag="qwen2.5:72b",
        lumo_profile="lumo-max",
        params_b=72.7,
        num_layers=80,
        kv_heads=8,
        head_dim=128,
        max_context=131072,
        category="Frontier Multilingual Flagship",
        highlights="Best-in-class multilingual, math, structured JSON, and 128K context recall.",
    ),
    "qwen2.5-vl-7b": OpenWeightsModelSpec(
        id="qwen2.5-vl-7b",
        name="Qwen 2.5 VL 7B Instruct (Vision)",
        hf_repo="Qwen/Qwen2.5-VL-7B-Instruct",
        ollama_tag="qwen2.5vl:7b",
        lumo_profile="lumo-pro",
        params_b=8.3,
        num_layers=28,
        kv_heads=4,
        head_dim=128,
        max_context=32768,
        category="Multimodal Vision & OCR",
        highlights="Powers LUMO Vision & Screenshot Debugger for UI-to-code and stack traces.",
    ),
}

_GPU_TIERS: List[Dict[str, Any]] = [
    {"gpu": "NVIDIA RTX 3060 / 4060 Ti (12 GB)", "vram_gb": 12, "tp": 1, "bandwidth_gbps": 360, "hr_inr": 18, "hr_usd": 0.22},
    {"gpu": "NVIDIA RTX 4090 / A10G (24 GB)", "vram_gb": 24, "tp": 1, "bandwidth_gbps": 1008, "hr_inr": 38, "hr_usd": 0.45},
    {"gpu": "NVIDIA L40S / A6000 (48 GB)", "vram_gb": 48, "tp": 1, "bandwidth_gbps": 864, "hr_inr": 72, "hr_usd": 0.86},
    {"gpu": "NVIDIA A100 / H100 (80 GB)", "vram_gb": 80, "tp": 1, "bandwidth_gbps": 2039, "hr_inr": 135, "hr_usd": 1.60},
    {"gpu": "2× NVIDIA A100 / H100 (160 GB TP=2)", "vram_gb": 160, "tp": 2, "bandwidth_gbps": 4078, "hr_inr": 265, "hr_usd": 3.15},
    {"gpu": "4× NVIDIA H100 (320 GB TP=4)", "vram_gb": 320, "tp": 4, "bandwidth_gbps": 8156, "hr_inr": 520, "hr_usd": 6.20},
]


def calculate_vram_requirements(
    model_id: str,
    quantization: QuantFormat = "Q4_K_M",
    context_length: int = 16384,
    concurrent_users: int = 2,
    kv_cache_fp8: bool = True,
) -> Dict[str, Any]:
    """
    Calculates exact model weights VRAM, GQA KV-cache memory, CUDA overhead,
    recommended GPU hardware, Tensor Parallelism size, and estimated tokens/sec.
    """
    spec = CURATED_MODEL_CATALOG.get(model_id) or CURATED_MODEL_CATALOG["qwen2.5-coder-14b"]
    quant: QuantFormat = quantization if quantization in _QUANT_BITS else "Q4_K_M"
    bits = _QUANT_BITS[quant]

    safe_ctx = max(2048, min(int(context_length), spec.max_context))
    safe_users = max(1, min(int(concurrent_users), 64))

    # 1. Model weights in GB (1 GB = 1024^3 bytes -> ~1.0737e9 bytes)
    weights_gb = round((spec.params_b * 1e9 * (bits / 8.0)) / (1024 ** 3), 2)

    # 2. GQA KV-Cache in GB: 2 (K & V) * layers * kv_heads * head_dim * tokens * users * bytes_per_elem
    bytes_per_kv = 1.0 if kv_cache_fp8 else 2.0
    kv_bytes = 2.0 * spec.num_layers * spec.kv_heads * spec.head_dim * safe_ctx * safe_users * bytes_per_kv
    kv_cache_gb = round(kv_bytes / (1024 ** 3), 2)

    # 3. Runtime & CUDA activation overhead
    overhead_gb = round(max(1.1, 0.9 + (spec.params_b * 0.035) + (safe_users * 0.15)), 2)

    total_vram_gb = round(weights_gb + kv_cache_gb + overhead_gb, 2)

    # Match best GPU tier with >= 10% headroom
    chosen_gpu = _GPU_TIERS[-1]
    for tier in _GPU_TIERS:
        if tier["vram_gb"] >= total_vram_gb * 1.08:
            chosen_gpu = tier
            break

    # Memory-bandwidth bound autoregressive TPS estimate
    active_bytes_per_token = max(1.0, weights_gb * (1024 ** 3))
    raw_tps = (chosen_gpu["bandwidth_gbps"] * 1e9 * 0.62) / active_bytes_per_token
    est_tps = round(max(8.0, min(220.0, raw_tps / max(1.0, math.sqrt(safe_users)))), 1)
    headroom_gb = round(max(0.0, chosen_gpu["vram_gb"] - total_vram_gb), 2)

    return {
        "model": spec.to_dict(),
        "quantization": quant,
        "context_length": safe_ctx,
        "concurrent_users": safe_users,
        "kv_cache_fp8": kv_cache_fp8,
        "breakdown_gb": {
            "weights_gb": weights_gb,
            "kv_cache_gb": kv_cache_gb,
            "cuda_overhead_gb": overhead_gb,
            "total_vram_gb": total_vram_gb,
        },
        "recommendation": {
            "gpu_name": chosen_gpu["gpu"],
            "gpu_vram_gb": chosen_gpu["vram_gb"],
            "headroom_gb": headroom_gb,
            "tensor_parallel_size": chosen_gpu["tp"],
            "estimated_tps": est_tps,
            "est_cost_per_hour_inr": chosen_gpu["hr_inr"],
            "est_cost_per_hour_usd": chosen_gpu["hr_usd"],
        },
    }


def generate_deployment_bundle(
    model_id: str,
    target: DeployTarget = "vllm_docker",
    quantization: QuantFormat = "Q4_K_M",
    context_length: int = 16384,
    port: int = 8000,
) -> Dict[str, Any]:
    """Generates ready-to-run self-hosted deployment scripts & LUMO .env bindings."""
    calc = calculate_vram_requirements(
        model_id=model_id,
        quantization=quantization,
        context_length=context_length,
        concurrent_users=2,
    )
    spec = CURATED_MODEL_CATALOG.get(model_id) or CURATED_MODEL_CATALOG["qwen2.5-coder-14b"]
    tp = calc["recommendation"]["tensor_parallel_size"]
    safe_ctx = calc["context_length"]
    safe_port = max(1024, min(int(port), 65535))

    if target == "vllm_docker":
        filename = "docker-compose.lumo-vllm.yml"
        code = f"""services:
  lumo-vllm-engine:
    image: vllm/vllm-openai:latest
    container_name: lumo-vllm-{spec.id}
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: {tp}
              capabilities: [gpu]
    ports:
      - "{safe_port}:8000"
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
    environment:
      - HUGGING_FACE_HUB_TOKEN=${{HF_TOKEN:-}}
    command: >
      --model {spec.hf_repo}
      --served-model-name {spec.lumo_profile} {spec.hf_repo}
      --tensor-parallel-size {tp}
      --max-model-len {safe_ctx}
      --gpu-memory-utilization 0.90
      --kv-cache-dtype fp8
      --enable-auto-tool-choice
      --tool-call-parser hermes
    ipc: host
    restart: unless-stopped"""

    elif target == "llama_cpp":
        filename = "run-lumo-llamacpp.sh"
        gguf_repo = f"{spec.hf_repo}-GGUF"
        code = f"""#!/usr/bin/env bash
set -euo pipefail

# LUMO Self-Hosted llama.cpp OpenAI-Compatible Server ({spec.name})
# Recommended Hardware: {calc['recommendation']['gpu_name']} (~{calc['breakdown_gb']['total_vram_gb']} GB VRAM)

docker run --gpus all -it --rm \\
  -p {safe_port}:8080 \\
  -v ~/.cache/llama.cpp:/root/.cache/llama.cpp \\
  ghcr.io/ggerganov/llama.cpp:server-cuda \\
  -hf {gguf_repo}:{quantization} \\
  --alias {spec.lumo_profile} \\
  --host 0.0.0.0 \\
  --port 8080 \\
  --ctx-size {safe_ctx} \\
  --n-gpu-layers 99 \\
  --flash-attn \\
  --parallel 2"""

    elif target == "ollama":
        filename = "Modelfile.lumo"
        code = f"""# Save as Modelfile.lumo and run:
#   ollama create {spec.lumo_profile} -f Modelfile.lumo
#   ollama serve

FROM {spec.ollama_tag}

PARAMETER num_ctx {safe_ctx}
PARAMETER temperature 0.35
PARAMETER top_p 0.9

SYSTEM \"\"\"
You are {spec.lumo_profile.upper()}, a private self-hosted AI model running on LUMO AI.
Deliver accurate, production-grade answers matching the user's language (English or Hinglish).
\"\"\""""

    else:
        filename = ".env.lumo-inference"
        code = f"""# Add these variables to your LUMO Backend (Render / Docker / local .env)
LUMO_INFERENCE_BASE_URL=http://YOUR_GPU_SERVER_IP:{safe_port}/v1
LUMO_INFERENCE_BACKEND=vllm
LUMO_DEFAULT_MODEL={spec.lumo_profile}
LUMO_INFERENCE_API_KEY=lumo-self-hosted-secret-key
LUMO_INFERENCE_TIMEOUT_SECONDS=180"""

    return {
        "target": target,
        "filename": filename,
        "model": spec.to_dict(),
        "vram_estimate": calc,
        "code": code,
    }


@dataclass
class RegisteredInferenceNode:
    id: str
    name: str
    base_url: str
    backend_engine: BackendEngine
    gpu_label: str
    status: str = "UNPROBED"  # READY | UNREACHABLE | ERROR | UNPROBED
    latency_ms: Optional[float] = None
    discovered_models: List[str] = field(default_factory=list)
    last_checked_at: Optional[str] = None
    last_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "base_url": self.base_url,
            "backend_engine": self.backend_engine,
            "gpu_label": self.gpu_label,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "discovered_models": list(self.discovered_models),
            "last_checked_at": self.last_checked_at,
            "last_error": self.last_error,
        }


class SelfHostedModelHubEngine:
    """
    Production Self-Hosted Model Hub, VRAM Calculator & GPU Cluster Manager for LUMO AI.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, RegisteredInferenceNode] = {}
        self._seed_env_node_if_present()

    def _seed_env_node_if_present(self) -> None:
        env_url = (os.getenv("LUMO_INFERENCE_BASE_URL") or "").strip().rstrip("/")
        if env_url:
            self._nodes["primary-env"] = RegisteredInferenceNode(
                id="primary-env",
                name="Primary Configured Inference Node",
                base_url=env_url,
                backend_engine="vllm",
                gpu_label="Environment Configured GPU",
                status="UNPROBED",
            )

    def list_catalog(self, profile_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        items = list(CURATED_MODEL_CATALOG.values())
        if profile_filter and profile_filter.strip():
            items = [m for m in items if m.lumo_profile == profile_filter.strip()]
        return [m.to_dict() for m in items]

    def register_node(
        self,
        name: str,
        base_url: str,
        backend_engine: BackendEngine = "vllm",
        gpu_label: str = "Self-Hosted GPU",
    ) -> RegisteredInferenceNode:
        clean_url = validate_inference_node_url(base_url)
        node_id = f"node-{uuid.uuid4().hex[:8]}"
        node = RegisteredInferenceNode(
            id=node_id,
            name=(name or "GPU Worker").strip()[:80],
            base_url=clean_url,
            backend_engine=backend_engine,
            gpu_label=(gpu_label or "GPU Node").strip()[:80],
        )
        self._nodes[node_id] = node
        return node

    def delete_node(self, node_id: str) -> bool:
        return self._nodes.pop(node_id, None) is not None

    async def probe_node(self, node_id: str) -> RegisteredInferenceNode:
        node = self._nodes.get(node_id)
        if not node:
            raise KeyError(f"Inference node '{node_id}' not found.")

        validate_inference_node_url(node.base_url)
        probe_url = (
            node.base_url
            if node.base_url.endswith("/models")
            else (
                f"{node.base_url}/models"
                if node.base_url.endswith("/v1")
                else f"{node.base_url}/v1/models"
            )
        )

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=False) as client:
                resp = await client.get(probe_url, headers={"Accept": "application/json"})
                latency = round((time.perf_counter() - t0) * 1000.0, 1)
                node.latency_ms = latency
                node.last_checked_at = datetime.now(timezone.utc).isoformat()

                if resp.status_code >= 400:
                    node.status = "ERROR"
                    node.last_error = f"HTTP {resp.status_code} from {probe_url}"
                else:
                    data = resp.json()
                    raw_models = data.get("data") if isinstance(data, dict) else []
                    node.discovered_models = [
                        str(m.get("id"))
                        for m in (raw_models or [])
                        if isinstance(m, dict) and m.get("id")
                    ][:20]
                    node.status = "READY"
                    node.last_error = None
        except Exception as exc:
            node.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            node.last_checked_at = datetime.now(timezone.utc).isoformat()
            node.status = "UNREACHABLE"
            node.last_error = str(exc)[:220]

        return node

    def get_status(self) -> Dict[str, Any]:
        llm_ready = ai_client.is_configured()
        return {
            "ready": True,
            "runtime_inference_configured": llm_ready,
            "runtime_status_label": "READY" if llm_ready else "MODEL NOT CONFIGURED",
            "catalog_count": len(CURATED_MODEL_CATALOG),
            "catalog": self.list_catalog(),
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "quantization_formats": list(_QUANT_BITS.keys()),
            "detail": (
                None
                if llm_ready
                else "Model Hub catalog, VRAM calculator, and 1-click Docker/llama.cpp/Ollama deployers are READY. Set LUMO_INFERENCE_BASE_URL to connect live GPU inference."
            ),
        }


model_hub_engine = SelfHostedModelHubEngine()
