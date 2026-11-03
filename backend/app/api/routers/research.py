from dataclasses import asdict
from typing import Dict, List
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies.auth import get_current_user
from app.models.core import User
from app.research.architecture import LumoTransformerConfig
from app.research.evaluator import lumo_benchmark_evaluator
from app.research.trainer import LumoAlignmentTrainer, QLoRATrainingConfig
from app.schemas.research import (
    AlignmentSimulationRequest,
    ArchitectureInspectRequest,
    ArchitectureInspectResponse,
    BenchmarkEvaluateRequest,
    BenchmarkEvaluateResponse,
)

router = APIRouter(prefix="/api/v1/research", tags=["LUMO Original Model Research"])

@router.post(
    "/architecture/inspect",
    response_model=ArchitectureInspectResponse,
    status_code=status.HTTP_200_OK,
)
async def inspect_lumo_architecture(
    payload: ArchitectureInspectRequest,
    _current_user: User = Depends(get_current_user),
) -> ArchitectureInspectResponse:
    try:
        cfg = LumoTransformerConfig(
            model_name=payload.model_name,
            vocab_size=payload.vocab_size,
            hidden_size=payload.hidden_size,
            intermediate_size=payload.intermediate_size,
            num_hidden_layers=payload.num_hidden_layers,
            num_attention_heads=payload.num_attention_heads,
            num_key_value_heads=payload.num_key_value_heads,
            max_position_embeddings=payload.max_position_embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    trainer = LumoAlignmentTrainer(model_config=cfg, qlora_config=QLoRATrainingConfig())
    return ArchitectureInspectResponse(
        model_name=cfg.model_name,
        head_dim=cfg.head_dim,
        gqa_group_ratio=cfg.num_key_value_groups,
        parameter_breakdown=cfg.estimate_parameter_breakdown(),
        qlora_summary=trainer.compute_trainable_summary(),
    )

@router.post("/alignment/simulate", status_code=status.HTTP_200_OK)
async def simulate_qlora_dpo_alignment(
    payload: AlignmentSimulationRequest,
    _current_user: User = Depends(get_current_user),
) -> Dict[str, object]:
    base_cfg = LumoTransformerConfig()
    qlora_cfg = QLoRATrainingConfig(
        lora_r=payload.lora_r,
        lora_alpha=payload.lora_alpha,
        dpo_beta=payload.dpo_beta,
        max_steps=payload.num_steps,
    )
    trainer = LumoAlignmentTrainer(model_config=base_cfg, qlora_config=qlora_cfg)
    return {
        "trainable_summary": trainer.compute_trainable_summary(),
        "trajectory": trainer.simulate_alignment_curve(num_steps=payload.num_steps),
    }

@router.post(
    "/benchmarks/evaluate",
    response_model=BenchmarkEvaluateResponse,
    status_code=status.HTTP_200_OK,
)
async def run_checkpoint_benchmarks(
    payload: BenchmarkEvaluateRequest,
    _current_user: User = Depends(get_current_user),
) -> BenchmarkEvaluateResponse:
    report = lumo_benchmark_evaluator.evaluate_checkpoint(
        model_name=payload.model_name,
        hidden_size=payload.hidden_size,
        num_layers=payload.num_layers,
        dpo_aligned=payload.dpo_aligned,
    )
    return BenchmarkEvaluateResponse(**asdict(report))
