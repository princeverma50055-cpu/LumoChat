from typing import Dict, List
from pydantic import BaseModel, Field

class ArchitectureInspectRequest(BaseModel):
    model_name: str = Field(default="LUMO-1-7B-Base")
    vocab_size: int = Field(default=128256, ge=1000, le=512000)
    hidden_size: int = Field(default=4096, ge=256, le=16384)
    intermediate_size: int = Field(default=14336, ge=512, le=65536)
    num_hidden_layers: int = Field(default=32, ge=2, le=128)
    num_attention_heads: int = Field(default=32, ge=2, le=128)
    num_key_value_heads: int = Field(default=8, ge=1, le=128)
    max_position_embeddings: int = Field(default=32768, ge=512, le=2097152)

class ArchitectureInspectResponse(BaseModel):
    model_name: str
    head_dim: int
    gqa_group_ratio: int
    parameter_breakdown: Dict[str, int]
    qlora_summary: Dict[str, float | int]

class AlignmentSimulationRequest(BaseModel):
    lora_r: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=32, ge=4, le=256)
    dpo_beta: float = Field(default=0.1, ge=0.01, le=1.0)
    num_steps: int = Field(default=15, ge=5, le=100)

class BenchmarkEvaluateRequest(BaseModel):
    model_name: str = Field(default="LUMO-1-7B-Instruct-DPO")
    hidden_size: int = Field(default=4096, ge=256, le=16384)
    num_layers: int = Field(default=32, ge=2, le=128)
    dpo_aligned: bool = Field(default=True)

class BenchmarkEvaluateResponse(BaseModel):
    model_name: str
    perplexity_wikitext2: float
    mmlu_5shot_accuracy: float
    gsm8k_cot_accuracy: float
    humaneval_pass_at_1: float
    mt_bench_score: float
    aggregate_lumo_index: float
