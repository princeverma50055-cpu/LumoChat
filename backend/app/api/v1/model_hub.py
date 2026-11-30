from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.ai.model_hub import (
    BackendEngine,
    DeployTarget,
    QuantFormat,
    calculate_vram_requirements,
    generate_deployment_bundle,
    model_hub_engine,
)

router = APIRouter(prefix="/model-hub", tags=["Self-Hosted Model Hub & Cluster Deployer"])


class VramCalcRequest(BaseModel):
    model_id: str = Field(default="qwen2.5-coder-14b", max_length=64)
    quantization: QuantFormat = Field(default="Q4_K_M")
    context_length: int = Field(default=16384, ge=2048, le=131072)
    concurrent_users: int = Field(default=2, ge=1, le=64)
    kv_cache_fp8: bool = Field(default=True)


class DeployConfigRequest(BaseModel):
    model_id: str = Field(default="qwen2.5-coder-14b", max_length=64)
    target: DeployTarget = Field(default="vllm_docker")
    quantization: QuantFormat = Field(default="Q4_K_M")
    context_length: int = Field(default=16384, ge=2048, le=131072)
    port: int = Field(default=8000, ge=1024, le=65535)


class RegisterNodeRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    base_url: str = Field(..., min_length=8, max_length=512)
    backend_engine: BackendEngine = Field(default="vllm")
    gpu_label: str = Field(default="Self-Hosted GPU", max_length=80)


@router.get("/status")
async def model_hub_status(profile: Optional[str] = Query(default=None)):
    data = model_hub_engine.get_status()
    if profile:
        data["catalog"] = model_hub_engine.list_catalog(profile_filter=profile)
    return data


@router.post("/vram-calc")
async def compute_vram_estimate(payload: VramCalcRequest):
    return calculate_vram_requirements(
        model_id=payload.model_id,
        quantization=payload.quantization,
        context_length=payload.context_length,
        concurrent_users=payload.concurrent_users,
        kv_cache_fp8=payload.kv_cache_fp8,
    )


@router.post("/deploy-config")
async def build_deploy_bundle(payload: DeployConfigRequest):
    return generate_deployment_bundle(
        model_id=payload.model_id,
        target=payload.target,
        quantization=payload.quantization,
        context_length=payload.context_length,
        port=payload.port,
    )


@router.post("/nodes")
async def register_inference_node(payload: RegisterNodeRequest):
    try:
        node = model_hub_engine.register_node(
            name=payload.name,
            base_url=payload.base_url,
            backend_engine=payload.backend_engine,
            gpu_label=payload.gpu_label,
        )
        probed = await model_hub_engine.probe_node(node.id)
        return {"status": "REGISTERED", "node": probed.to_dict()}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/nodes/{node_id}/probe")
async def probe_inference_node(node_id: str):
    try:
        node = await model_hub_engine.probe_node(node_id)
        return {"node": node.to_dict()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/nodes/{node_id}")
async def delete_inference_node(node_id: str):
    if not model_hub_engine.delete_node(node_id):
        raise HTTPException(status_code=404, detail="Inference node not found.")
    return {"status": "DELETED", "node_id": node_id}
