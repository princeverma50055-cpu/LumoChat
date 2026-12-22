"""LUMO Pro post-training subpackage: provenance governance, SFT, and DPO."""

from __future__ import annotations

from lumo_foundation.post_training.preference import (
    DPOConfig,
    DPODataset,
    DPOEvaluationMetrics,
    DPOReport,
    LumoDPOTrainer,
    PreferenceExample,
    compute_dpo_loss,
    compute_masked_sequence_logps,
    load_preference_examples,
)
from lumo_foundation.post_training.provenance import (
    CAPABILITY_DOMAINS,
    CapabilityModuleSpec,
    PostTrainingDatasetProvenance,
    PostTrainingPolicyError,
    load_post_training_provenance,
    validate_post_training_provenance,
)
from lumo_foundation.post_training.sft import (
    LumoSFTDataset,
    LumoSFTTrainer,
    SFTConfig,
    SFTConversationRecord,
    SFTReport,
    load_sft_conversations,
)

__all__ = [
    "CAPABILITY_DOMAINS",
    "PostTrainingPolicyError",
    "PostTrainingDatasetProvenance",
    "CapabilityModuleSpec",
    "validate_post_training_provenance",
    "load_post_training_provenance",
    "SFTConfig",
    "SFTConversationRecord",
    "SFTReport",
    "LumoSFTDataset",
    "LumoSFTTrainer",
    "load_sft_conversations",
    "DPOConfig",
    "PreferenceExample",
    "DPOEvaluationMetrics",
    "DPOReport",
    "DPODataset",
    "compute_masked_sequence_logps",
    "compute_dpo_loss",
    "LumoDPOTrainer",
    "load_preference_examples",
]
