"""Stage B: Direct Preference Optimization (DPO) for LUMO Pro."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from lumo_foundation.checkpointing import (
    LumoCheckpointManager,
    verify_checkpoint_directory,
)
from lumo_foundation.hardware import (
    PrecisionChoice,
    evaluate_training_preflight,
    resolve_device_and_precision,
)
from lumo_foundation.model import LumoProConfig, LumoProForCausalLM
from lumo_foundation.post_training.provenance import (
    PostTrainingDatasetProvenance,
    validate_post_training_provenance,
)
from lumo_foundation.tokenizer import ChatMessage, LumoTokenizer
from lumo_foundation.training.optimizer import build_adamw_optimizer
from lumo_foundation.training.reproducibility import (
    collect_reproducibility_record,
    seed_everything,
)
from lumo_foundation.training.scheduler import create_warmup_cosine_scheduler


@dataclass
class DPOConfig:
    """Versioned configuration for Direct Preference Optimization (DPO)."""

    dpo_config_version: str = "lumo-dpo-v1"
    run_name: str = "lumo-pro-dpo"
    seed: int = 42
    deterministic: bool = False

    sft_checkpoint_dir: str = "artifacts/lumo-pro/sft/run-001/checkpoints/best"
    tokenizer_dir: str = "artifacts/lumo-pro/tokenizer/v1"
    output_dir: str = "artifacts/lumo-pro/dpo/run-001"

    beta: float = 0.1
    label_smoothing: float = 0.0
    average_log_prob: bool = False
    max_seq_len: int = 512

    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-5
    min_learning_rate: float = 1e-6
    warmup_steps: int = 10
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0

    num_epochs: int = 1
    max_steps: int | None = None
    eval_interval: int = 25
    checkpoint_interval: int = 50
    precision: PrecisionChoice = "auto"
    gradient_checkpointing: bool = False
    allow_cpu_training: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.beta <= 0.0:
            raise ValueError(f"DPO beta must be > 0, got {self.beta}.")
        if not (0.0 <= self.label_smoothing < 0.5):
            raise ValueError(f"label_smoothing must be in [0.0, 0.5), got {self.label_smoothing}.")
        if self.max_seq_len < 8:
            raise ValueError(f"max_seq_len must be >= 8, got {self.max_seq_len}.")
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("batch_size and gradient_accumulation_steps must be >= 1.")
        if self.learning_rate <= 0.0 or not (0.0 <= self.min_learning_rate <= self.learning_rate):
            raise ValueError("Invalid learning_rate / min_learning_rate bounds.")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be >= 1 when specified.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> DPOConfig:
        src = Path(path)
        raw = src.read_text(encoding="utf-8")
        data = yaml.safe_load(raw) if src.suffix.lower() in {".yml", ".yaml"} else json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in DPO config {src}.")
        return cls(**data)


@dataclass(frozen=True)
class PreferenceExample:
    """Validated preference pair (prompt context + distinct chosen & rejected replies)."""

    example_id: str
    prompt_messages: list[ChatMessage]
    chosen: str
    rejected: str
    capability: str = "instruction_following"

    def __post_init__(self) -> None:
        if not self.prompt_messages:
            raise ValueError(f"PreferenceExample {self.example_id!r} has empty prompt_messages.")
        if not self.chosen.strip() or not self.rejected.strip():
            raise ValueError(
                f"PreferenceExample {self.example_id!r} must have non-empty chosen and rejected responses."
            )
        if self.chosen.strip() == self.rejected.strip():
            raise ValueError(
                f"PreferenceExample {self.example_id!r} rejected: chosen and rejected responses are identical."
            )


@dataclass(frozen=True)
class DPOEvaluationMetrics:
    step: int
    dpo_loss: float
    preference_accuracy: float
    mean_reward_margin: float
    mean_chosen_reward: float
    mean_rejected_reward: float
    pairs_evaluated: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DPOReport:
    run_name: str
    status: str
    method: str
    sft_checkpoint_dir: str
    sft_checkpoint_sha256: str
    provenance_hash: str
    global_step: int
    epochs_completed: int
    train_pairs_count: int
    val_pairs_count: int
    initial_dpo_loss: float | None
    final_dpo_loss: float | None
    best_val_loss: float | None
    best_val_preference_accuracy: float | None
    elapsed_wall_sec: float
    reproducibility: dict[str, Any]
    validation_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out


def load_preference_examples(jsonl_path: str | Path) -> list[PreferenceExample]:
    """Load and validate preference JSONL records.

    Accepts either:
      - {"prompt": "...", "chosen": "...", "rejected": "..."} (optional "system")
      - {"prompt_messages": [{"role": "user", "content": "..."}], "chosen": "...", "rejected": "..."}
    """
    path = Path(jsonl_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Preference dataset not found: {path}")

    examples: list[PreferenceExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Preference record at {path}:{line_no} must be a JSON object.")

            if "prompt_messages" in obj and isinstance(obj["prompt_messages"], list):
                prompt_msgs = [
                    ChatMessage(role=m["role"], content=str(m["content"]))  # type: ignore[arg-type]
                    for m in obj["prompt_messages"]
                ]
            elif isinstance(obj.get("prompt"), str) and obj["prompt"].strip():
                prompt_msgs = []
                if isinstance(obj.get("system"), str) and obj["system"].strip():
                    prompt_msgs.append(ChatMessage(role="system", content=obj["system"]))
                prompt_msgs.append(ChatMessage(role="user", content=obj["prompt"]))
            else:
                raise ValueError(
                    f"Preference record at {path}:{line_no} must provide 'prompt' or 'prompt_messages'."
                )

            examples.append(
                PreferenceExample(
                    example_id=str(obj.get("id") or f"pref-{line_no}"),
                    prompt_messages=prompt_msgs,
                    chosen=str(obj.get("chosen", "")),
                    rejected=str(obj.get("rejected", "")),
                    capability=str(obj.get("capability") or "instruction_following"),
                )
            )

    if not examples:
        raise ValueError(f"Preference dataset {path} produced zero valid pairs.")
    return examples


class DPODataset(Dataset[dict[str, torch.Tensor]]):
    """Encodes chosen and rejected responses with assistant-only label masks for DPO."""

    def __init__(
        self,
        examples: list[PreferenceExample],
        tokenizer: LumoTokenizer,
        max_seq_len: int,
    ) -> None:
        self.pad_token_id = tokenizer.pad_token_id
        self.max_seq_len = max_seq_len
        self.items: list[dict[str, list[int]]] = []

        for ex in examples:
            chosen_enc = tokenizer.encode_chat_for_sft(
                messages=[*ex.prompt_messages, ChatMessage(role="assistant", content=ex.chosen)],
                max_length=max_seq_len,
                train_on_tool_calls=False,
            )
            rejected_enc = tokenizer.encode_chat_for_sft(
                messages=[*ex.prompt_messages, ChatMessage(role="assistant", content=ex.rejected)],
                max_length=max_seq_len,
                train_on_tool_calls=False,
            )
            if chosen_enc.assistant_token_count == 0 or rejected_enc.assistant_token_count == 0:
                continue

            c_ids, c_lbl, c_mask = self._pad(chosen_enc.input_ids, chosen_enc.labels)
            r_ids, r_lbl, r_mask = self._pad(rejected_enc.input_ids, rejected_enc.labels)
            self.items.append(
                {
                    "chosen_input_ids": c_ids,
                    "chosen_labels": c_lbl,
                    "chosen_attention_mask": c_mask,
                    "rejected_input_ids": r_ids,
                    "rejected_labels": r_lbl,
                    "rejected_attention_mask": r_mask,
                }
            )

        if not self.items:
            raise ValueError("DPODataset retained zero pairs with valid assistant tokens.")

    def _pad(self, ids: list[int], labels: list[int]) -> tuple[list[int], list[int], list[int]]:
        pad_len = self.max_seq_len - len(ids)
        mask = [1] * len(ids) + [0] * pad_len
        if pad_len > 0:
            ids = ids + [self.pad_token_id] * pad_len
            labels = labels + [-100] * pad_len
        return ids, labels, mask

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: torch.tensor(v, dtype=torch.long) for k, v in self.items[idx].items()}


def compute_masked_sequence_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average_log_prob: bool = False,
) -> torch.Tensor:
    """Compute exact per-sequence log-probabilities strictly over non-masked (`!= -100`) tokens.

    Computed in float32 for numerical stability under BF16/FP16 mixed precision.
    """
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            f"Logits batch/seq shape {tuple(logits.shape[:2])} != labels shape {tuple(labels.shape)}."
        )
    shift_logits = logits[:, :-1, :].to(torch.float32)
    shift_labels = labels[:, 1:].to(torch.long)
    loss_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    masked_sum = (token_logps * loss_mask.to(torch.float32)).sum(dim=-1)

    if average_log_prob:
        denom = loss_mask.to(torch.float32).sum(dim=-1).clamp(min=1.0)
        return masked_sum / denom
    return masked_sum


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable Direct Preference Optimization loss (Rafailov et al., 2023)."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits_diff = pi_logratios - ref_logratios

    losses = (
        -F.logsigmoid(beta * logits_diff) * (1.0 - label_smoothing)
        - F.logsigmoid(-beta * logits_diff) * label_smoothing
    )
    chosen_rewards = (beta * (policy_chosen_logps - ref_chosen_logps)).detach()
    rejected_rewards = (beta * (policy_rejected_logps - ref_rejected_logps)).detach()
    return losses.mean(), chosen_rewards, rejected_rewards


class LumoDPOTrainer:
    """Executes Stage B Direct Preference Optimization using our own SFT checkpoint + frozen ref."""

    def __init__(
        self,
        config: DPOConfig,
        provenance: PostTrainingDatasetProvenance,
        train_examples: list[PreferenceExample],
        val_examples: list[PreferenceExample] | None = None,
        provenance_base_dir: Path | None = None,
    ) -> None:
        config.validate()
        validate_post_training_provenance(
            provenance,
            base_dir=provenance_base_dir,
            require_file_exists=False,
        )
        if provenance.stage != "preference":
            raise ValueError(f"Expected provenance.stage='preference', got {provenance.stage!r}.")

        self.config = config
        self.provenance = provenance
        self.output_dir = Path(config.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer = LumoTokenizer.load(config.tokenizer_dir, verify_checksums=True)
        sft_ckpt_dir = Path(config.sft_checkpoint_dir).resolve()
        self.sft_verification = verify_checkpoint_directory(
            sft_ckpt_dir, check_tensor_finiteness=True, require_training_state=False
        )
        model_cfg = LumoProConfig.load(sft_ckpt_dir / "model_config.json")
        self.tokenizer.validate_model_compatibility(model_cfg)

        # Preflight accounts for policy + frozen reference model
        self.preflight = evaluate_training_preflight(
            model_config=model_cfg,
            batch_size=config.batch_size * 2,
            seq_len=config.max_seq_len,
            precision=config.precision,
            gradient_checkpointing=config.gradient_checkpointing,
            storage_path=self.output_dir,
            allow_cpu_training=config.allow_cpu_training,
        )
        if not self.preflight.passed:
            raise RuntimeError(
                "DPO hardware preflight failed: " + "; ".join(self.preflight.blocking_issues)
            )

        self.device, self.precision_name, self.amp_dtype = resolve_device_and_precision(
            requested_precision=config.precision,
            hardware=self.preflight.hardware,
            prefer_cpu=(not self.preflight.hardware.cuda_available),
        )

        # Load policy model from our verified SFT checkpoint
        self.policy_model = LumoProForCausalLM(model_cfg)
        ckpt_loader = LumoCheckpointManager(sft_ckpt_dir.parent)
        ckpt_loader.load_checkpoint(
            target=sft_ckpt_dir,
            model=self.policy_model,
            map_location=self.device,
            restore_rng=False,
            verify_integrity=False,
        )
        if config.gradient_checkpointing:
            self.policy_model.gradient_checkpointing_enable()

        # Create frozen reference model copy (zero gradients)
        self.ref_model = copy.deepcopy(self.policy_model).to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.train_ds = DPODataset(train_examples, self.tokenizer, max_seq_len=config.max_seq_len)
        self.val_ds = (
            DPODataset(val_examples, self.tokenizer, max_seq_len=config.max_seq_len)
            if val_examples
            else None
        )

        gen = torch.Generator()
        gen.manual_seed(config.seed)
        self.train_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
            self.train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            generator=gen,
        )
        self.val_loader: DataLoader[dict[str, torch.Tensor]] | None = (
            DataLoader(self.val_ds, batch_size=config.batch_size, shuffle=False)
            if self.val_ds is not None and len(self.val_ds) > 0
            else None
        )

        steps_per_epoch = max(1, math.ceil(len(self.train_loader) / config.gradient_accumulation_steps))
        self.total_steps = (
            config.max_steps
            if config.max_steps is not None
            else steps_per_epoch * config.num_epochs
        )

        self.optimizer = build_adamw_optimizer(self.policy_model, config, self.device)  # type: ignore[arg-type]
        self.scheduler = create_warmup_cosine_scheduler(
            optimizer=self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=self.total_steps,
            min_lr_ratio=config.min_learning_rate / config.learning_rate,
        )
        self.ckpt_manager = LumoCheckpointManager(self.output_dir / "checkpoints", max_keep_last=3)
        self.use_autocast = (
            (self.device.type == "cuda" and self.precision_name in {"bf16", "fp16"})
            or (self.device.type == "cpu" and self.precision_name == "bf16")
        )
        self.train_pairs_count = len(train_examples)
        self.val_pairs_count = len(val_examples) if val_examples else 0

    def _autocast_ctx(self) -> Any:
        if not self.use_autocast:
            return contextlib.nullcontext()
        return torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _forward_pair_logps(
        self,
        model: LumoProForCausalLM,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._autocast_ctx():
            c_out = model(
                input_ids=batch["chosen_input_ids"],
                attention_mask=batch["chosen_attention_mask"],
            )
            r_out = model(
                input_ids=batch["rejected_input_ids"],
                attention_mask=batch["rejected_attention_mask"],
            )
        c_logps = compute_masked_sequence_logps(
            c_out.logits, batch["chosen_labels"], average_log_prob=self.config.average_log_prob
        )
        r_logps = compute_masked_sequence_logps(
            r_out.logits, batch["rejected_labels"], average_log_prob=self.config.average_log_prob
        )
        return c_logps, r_logps

    @torch.no_grad()
    def evaluate(self, step: int) -> DPOEvaluationMetrics:
        if self.val_loader is None:
            raise ValueError("Cannot evaluate DPO without val_loader.")
        was_training = self.policy_model.training
        self.policy_model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_margin = 0.0
        total_chosen = 0.0
        total_rejected = 0.0
        pairs = 0
        try:
            for batch in self.val_loader:
                moved = {k: v.to(self.device) for k, v in batch.items()}
                bs = int(moved["chosen_input_ids"].shape[0])
                pi_c, pi_r = self._forward_pair_logps(self.policy_model, moved)
                ref_c, ref_r = self._forward_pair_logps(self.ref_model, moved)
                loss, c_rew, r_rew = compute_dpo_loss(
                    pi_c,
                    pi_r,
                    ref_c,
                    ref_r,
                    beta=self.config.beta,
                    label_smoothing=self.config.label_smoothing,
                )
                total_loss += float(loss.item()) * bs
                total_acc += float((c_rew > r_rew).to(torch.float32).sum().item())
                total_margin += float((c_rew - r_rew).sum().item())
                total_chosen += float(c_rew.sum().item())
                total_rejected += float(r_rew.sum().item())
                pairs += bs
        finally:
            if was_training:
                self.policy_model.train()

        denom = max(1, pairs)
        return DPOEvaluationMetrics(
            step=step,
            dpo_loss=round(total_loss / denom, 6),
            preference_accuracy=round(total_acc / denom, 4),
            mean_reward_margin=round(total_margin / denom, 6),
            mean_chosen_reward=round(total_chosen / denom, 6),
            mean_rejected_reward=round(total_rejected / denom, 6),
            pairs_evaluated=pairs,
        )

    def train(self) -> DPOReport:
        """Run genuine DPO preference optimization and save verified checkpoints."""
        seed_everything(self.config.seed, deterministic=self.config.deterministic)
        t_wall = time.perf_counter()

        repro = collect_reproducibility_record(
            seed=self.config.seed,
            deterministic=self.config.deterministic,
            training_config_hash=self.config.config_hash(),
            model_config_hash=self.policy_model.config.config_hash(),
            model_architecture_version=self.policy_model.config.architecture_version,
            dataset_manifest_hash=self.provenance.provenance_hash(),
            tokenizer_hash=self.tokenizer.master_sha256,
            tokenizer_version=self.tokenizer.tokenizer_version,
            hardware=self.preflight.hardware,
        )
        self.config.save(self.output_dir / "dpo_config.json")

        self.policy_model.train()
        self.optimizer.zero_grad(set_to_none=True)

        global_step = 0
        epoch = 0
        grad_accum = self.config.gradient_accumulation_steps
        accum_count = 0
        accum_loss = 0.0
        step_losses: list[float] = []
        val_history: list[DPOEvaluationMetrics] = []
        best_val_loss: float | None = None
        best_val_acc: float | None = None
        log_file = self.output_dir / "dpo_metrics.jsonl"

        def _ckpt_meta() -> dict[str, Any]:
            return {
                "stage": "dpo",
                "sft_checkpoint_sha256": self.sft_verification.master_sha256,
                "dataset_manifest_hash": self.provenance.provenance_hash(),
                "tokenizer_version": self.tokenizer.tokenizer_version,
                "tokenizer_sha256": self.tokenizer.master_sha256,
                "training_config_hash": self.config.config_hash(),
                "training_config": self.config.to_dict(),
            }

        while global_step < self.total_steps:
            for batch in self.train_loader:
                if global_step >= self.total_steps:
                    break
                moved = {k: v.to(self.device) for k, v in batch.items()}
                with torch.no_grad():
                    ref_c, ref_r = self._forward_pair_logps(self.ref_model, moved)

                pi_c, pi_r = self._forward_pair_logps(self.policy_model, moved)
                loss, c_rew, r_rew = compute_dpo_loss(
                    pi_c,
                    pi_r,
                    ref_c,
                    ref_r,
                    beta=self.config.beta,
                    label_smoothing=self.config.label_smoothing,
                )
                loss_val = float(loss.detach().to(torch.float32).item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite DPO loss at step {global_step + 1}: {loss_val}")

                (loss / float(grad_accum)).backward()
                accum_loss += loss_val
                accum_count += 1

                if accum_count < grad_accum:
                    continue

                if self.config.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.policy_model.parameters(), max_norm=self.config.max_grad_norm
                    )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                lr_now = float(self.optimizer.param_groups[0]["lr"])
                self.scheduler.step()

                global_step += 1
                mean_step_loss = round(accum_loss / float(accum_count), 6)
                step_losses.append(mean_step_loss)
                margin = round(float((c_rew - r_rew).mean().item()), 6)
                acc = round(float((c_rew > r_rew).to(torch.float32).mean().item()), 4)

                with log_file.open("a", encoding="utf-8") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "type": "dpo_step",
                                "step": global_step,
                                "epoch": epoch,
                                "dpo_loss": mean_step_loss,
                                "reward_margin": margin,
                                "preference_accuracy": acc,
                                "learning_rate": lr_now,
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )

                accum_count = 0
                accum_loss = 0.0

                is_best = False
                if self.val_loader is not None and global_step % self.config.eval_interval == 0:
                    vm = self.evaluate(global_step)
                    val_history.append(vm)
                    if best_val_loss is None or vm.dpo_loss < best_val_loss:
                        best_val_loss = vm.dpo_loss
                        best_val_acc = vm.preference_accuracy
                        is_best = True

                if global_step % self.config.checkpoint_interval == 0 or is_best:
                    self.ckpt_manager.save_checkpoint(
                        model=self.policy_model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        global_step=global_step,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                        is_best=is_best,
                        metadata=_ckpt_meta(),
                    )

            epoch += 1
            if self.config.max_steps is None and epoch >= self.config.num_epochs:
                break

        final_is_best = False
        if self.val_loader is not None and (not val_history or val_history[-1].step != global_step):
            vm = self.evaluate(global_step)
            val_history.append(vm)
            if best_val_loss is None or vm.dpo_loss < best_val_loss:
                best_val_loss = vm.dpo_loss
                best_val_acc = vm.preference_accuracy
                final_is_best = True

        if global_step > 0:
            self.ckpt_manager.save_checkpoint(
                model=self.policy_model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                global_step=global_step,
                epoch=epoch,
                best_val_loss=best_val_loss,
                is_best=final_is_best,
                metadata=_ckpt_meta(),
            )

        report = DPOReport(
            run_name=self.config.run_name,
            status="COMPLETED",
            method="DPO",
            sft_checkpoint_dir=str(Path(self.config.sft_checkpoint_dir).resolve()),
            sft_checkpoint_sha256=self.sft_verification.master_sha256,
            provenance_hash=self.provenance.provenance_hash(),
            global_step=global_step,
            epochs_completed=epoch,
            train_pairs_count=self.train_pairs_count,
            val_pairs_count=self.val_pairs_count,
            initial_dpo_loss=step_losses[0] if step_losses else None,
            final_dpo_loss=step_losses[-1] if step_losses else None,
            best_val_loss=best_val_loss,
            best_val_preference_accuracy=best_val_acc,
            elapsed_wall_sec=round(time.perf_counter() - t_wall, 4),
            reproducibility=repro.to_dict(),
            validation_history=[v.to_dict() for v in val_history],
        )
        report.save(self.output_dir / "dpo_report.json")
        return report
