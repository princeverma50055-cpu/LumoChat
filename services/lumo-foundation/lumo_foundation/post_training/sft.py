"""Stage A: Supervised Fine-Tuning (SFT) on top of our own LUMO Pro base checkpoint."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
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
from lumo_foundation.training.metrics import (
    StepMetrics,
    TrainingMetricsTracker,
    safe_perplexity,
)
from lumo_foundation.training.optimizer import build_adamw_optimizer
from lumo_foundation.training.reproducibility import (
    collect_reproducibility_record,
    seed_everything,
)
from lumo_foundation.training.scheduler import create_warmup_cosine_scheduler


@dataclass
class SFTConfig:
    """Versioned configuration for LUMO Pro Supervised Fine-Tuning."""

    sft_config_version: str = "lumo-sft-v1"
    run_name: str = "lumo-pro-sft"
    seed: int = 42
    deterministic: bool = False

    base_checkpoint_dir: str = "artifacts/lumo-pro/checkpoints/best"
    tokenizer_dir: str = "artifacts/lumo-pro/tokenizer/v1"
    output_dir: str = "artifacts/lumo-pro/sft/run-001"

    max_seq_len: int = 512
    pack_sequences: bool = True
    train_on_tool_calls: bool = True

    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    min_learning_rate: float = 5e-6
    warmup_steps: int = 20
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0

    num_epochs: int = 2
    max_steps: int | None = None
    eval_interval: int = 50
    checkpoint_interval: int = 100
    precision: PrecisionChoice = "auto"
    gradient_checkpointing: bool = False
    allow_cpu_training: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.max_seq_len < 8:
            raise ValueError(f"max_seq_len must be >= 8, got {self.max_seq_len}.")
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("batch_size and gradient_accumulation_steps must be >= 1.")
        if self.learning_rate <= 0.0 or not (0.0 <= self.min_learning_rate <= self.learning_rate):
            raise ValueError("Invalid learning_rate / min_learning_rate bounds.")
        if self.warmup_steps < 0 or self.weight_decay < 0.0 or self.max_grad_norm < 0.0:
            raise ValueError("warmup_steps, weight_decay, and max_grad_norm must be >= 0.")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be >= 1 when specified.")
        if self.max_steps is None and self.num_epochs < 1:
            raise ValueError("num_epochs must be >= 1 when max_steps is None.")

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
    def load(cls, path: str | Path) -> SFTConfig:
        src = Path(path)
        raw = src.read_text(encoding="utf-8")
        data = yaml.safe_load(raw) if src.suffix.lower() in {".yml", ".yaml"} else json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in SFT config {src}.")
        return cls(**data)


@dataclass(frozen=True)
class SFTConversationRecord:
    """Validated multi-turn chat training example."""

    example_id: str
    messages: list[ChatMessage]
    capability: str = "instruction_following"


@dataclass
class SFTReport:
    run_name: str
    status: str
    base_checkpoint_dir: str
    base_checkpoint_sha256: str
    provenance_hash: str
    capability_domain: str
    global_step: int
    epochs_completed: int
    packed_sequences: bool
    train_examples_count: int
    val_examples_count: int
    total_assistant_tokens_trained: int
    initial_train_loss: float | None
    final_train_loss: float | None
    best_val_loss: float | None
    best_val_perplexity: float | None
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


def load_sft_conversations(jsonl_path: str | Path) -> list[SFTConversationRecord]:
    """Load and strictly validate chat-format JSONL records for SFT.

    Every record must contain a `messages` list with at least one non-empty assistant turn.
    """
    path = Path(jsonl_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SFT dataset file not found: {path}")

    records: list[SFTConversationRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in SFT file {path}:{line_no}: {exc}") from exc

            if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list):
                raise ValueError(f"SFT record at {path}:{line_no} must contain a 'messages' list.")

            msgs: list[ChatMessage] = []
            has_assistant = False
            for m in obj["messages"]:
                if not isinstance(m, dict) or "role" not in m or "content" not in m:
                    raise ValueError(f"Malformed message in {path}:{line_no}: {m!r}")
                cm = ChatMessage(role=m["role"], content=str(m["content"]))  # type: ignore[arg-type]
                if cm.role == "assistant" and cm.content.strip():
                    has_assistant = True
                msgs.append(cm)

            if not has_assistant:
                raise ValueError(
                    f"SFT record at {path}:{line_no} contains no non-empty assistant response."
                )

            records.append(
                SFTConversationRecord(
                    example_id=str(obj.get("id") or f"sft-{line_no}"),
                    messages=msgs,
                    capability=str(obj.get("capability") or "instruction_following"),
                )
            )

    if not records:
        raise ValueError(f"SFT dataset {path} produced zero valid conversation records.")
    return records


class LumoSFTDataset(Dataset[dict[str, torch.Tensor]]):
    """Tokenized SFT dataset with assistant-only label masking and optional sequence packing.

    When `pack_sequences=True`, multiple conversations are packed into a single window of
    length `max_seq_len` with:
      - distinct `document_ids` per conversation (strict cross-conversation attention isolation)
      - reset `position_ids` starting at 0 for each packed conversation (clean RoPE alignment)
      - `-100` labels on `<|bos|>` and non-assistant tokens (zero cross-boundary loss leakage)
    """

    def __init__(
        self,
        records: list[SFTConversationRecord],
        tokenizer: LumoTokenizer,
        max_seq_len: int,
        pack_sequences: bool = True,
        train_on_tool_calls: bool = True,
    ) -> None:
        if max_seq_len < 8:
            raise ValueError(f"max_seq_len must be >= 8, got {max_seq_len}.")
        self.pad_token_id = tokenizer.pad_token_id
        self.max_seq_len = max_seq_len
        self.samples: list[dict[str, list[int]]] = []
        self.total_assistant_tokens = 0

        encoded_examples = []
        for rec in records:
            enc = tokenizer.encode_chat_for_sft(
                messages=rec.messages,
                max_length=max_seq_len,
                train_on_tool_calls=train_on_tool_calls,
            )
            if enc.assistant_token_count == 0 or len(enc.input_ids) < 2:
                continue
            encoded_examples.append(enc)
            self.total_assistant_tokens += enc.assistant_token_count

        if not encoded_examples:
            raise ValueError("No SFT examples retained non-zero trainable assistant tokens.")

        if pack_sequences:
            self._build_packed_samples(encoded_examples)
        else:
            self._build_unpacked_samples(encoded_examples)

    def _pad_sample(
        self,
        input_ids: list[int],
        labels: list[int],
        position_ids: list[int],
        document_ids: list[int],
    ) -> dict[str, list[int]]:
        seq_len = len(input_ids)
        pad_len = self.max_seq_len - seq_len
        attention_mask = [1] * seq_len + [0] * pad_len
        if pad_len > 0:
            pad_doc_id = (max(document_ids) + 1) if document_ids else 0
            input_ids = input_ids + [self.pad_token_id] * pad_len
            labels = labels + [-100] * pad_len
            position_ids = position_ids + [0] * pad_len
            document_ids = document_ids + [pad_doc_id] * pad_len
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "document_ids": document_ids,
        }

    def _build_unpacked_samples(self, encoded_examples: list[Any]) -> None:
        for enc in encoded_examples:
            length = len(enc.input_ids)
            self.samples.append(
                self._pad_sample(
                    input_ids=list(enc.input_ids),
                    labels=list(enc.labels),
                    position_ids=list(range(length)),
                    document_ids=[0] * length,
                )
            )

    def _build_packed_samples(self, encoded_examples: list[Any]) -> None:
        cur_ids: list[int] = []
        cur_labels: list[int] = []
        cur_pos: list[int] = []
        cur_docs: list[int] = []
        doc_counter = 0

        for enc in encoded_examples:
            ex_len = len(enc.input_ids)
            if cur_ids and len(cur_ids) + ex_len > self.max_seq_len:
                self.samples.append(self._pad_sample(cur_ids, cur_labels, cur_pos, cur_docs))
                cur_ids, cur_labels, cur_pos, cur_docs = [], [], [], []
                doc_counter = 0

            cur_ids.extend(enc.input_ids)
            cur_labels.extend(enc.labels)
            cur_pos.extend(range(ex_len))
            cur_docs.extend([doc_counter] * ex_len)
            doc_counter += 1

        if cur_ids:
            self.samples.append(self._pad_sample(cur_ids, cur_labels, cur_pos, cur_docs))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {k: torch.tensor(v, dtype=torch.long) for k, v in s.items()}


class LumoSFTTrainer:
    """Executes Stage A Supervised Fine-Tuning starting from a verified LUMO Pro checkpoint."""

    def __init__(
        self,
        config: SFTConfig,
        provenance: PostTrainingDatasetProvenance,
        train_records: list[SFTConversationRecord],
        val_records: list[SFTConversationRecord] | None = None,
        provenance_base_dir: Path | None = None,
    ) -> None:
        config.validate()
        validate_post_training_provenance(
            provenance,
            base_dir=provenance_base_dir,
            require_file_exists=False,
        )
        if provenance.stage not in {"sft", "capability"}:
            raise ValueError(f"Expected provenance.stage in ('sft', 'capability'), got {provenance.stage!r}.")

        self.config = config
        self.provenance = provenance
        self.output_dir = Path(config.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Verify and load our own tokenizer & base LUMO Pro checkpoint
        self.tokenizer = LumoTokenizer.load(config.tokenizer_dir, verify_checksums=True)
        base_ckpt_dir = Path(config.base_checkpoint_dir).resolve()
        self.base_verification = verify_checkpoint_directory(
            base_ckpt_dir, check_tensor_finiteness=True, require_training_state=False
        )
        if (
            self.base_verification.tokenizer_sha256
            and self.base_verification.tokenizer_sha256 != self.tokenizer.master_sha256
        ):
            raise ValueError(
                "Tokenizer SHA-256 mismatch between base checkpoint and loaded LUMO tokenizer."
            )

        model_cfg = LumoProConfig.load(base_ckpt_dir / "model_config.json")
        self.tokenizer.validate_model_compatibility(model_cfg)
        if config.max_seq_len > model_cfg.max_position_embeddings:
            raise ValueError(
                f"SFT max_seq_len ({config.max_seq_len}) exceeds model max_position_embeddings "
                f"({model_cfg.max_position_embeddings})."
            )

        # Hardware preflight check
        self.preflight = evaluate_training_preflight(
            model_config=model_cfg,
            batch_size=config.batch_size,
            seq_len=config.max_seq_len,
            precision=config.precision,
            gradient_checkpointing=config.gradient_checkpointing,
            storage_path=self.output_dir,
            allow_cpu_training=config.allow_cpu_training,
        )
        if not self.preflight.passed:
            raise RuntimeError(
                "SFT hardware preflight failed: " + "; ".join(self.preflight.blocking_issues)
            )

        self.device, self.precision_name, self.amp_dtype = resolve_device_and_precision(
            requested_precision=config.precision,
            hardware=self.preflight.hardware,
            prefer_cpu=(not self.preflight.hardware.cuda_available),
        )

        # Load base weights cleanly via LumoCheckpointManager
        self.model = LumoProForCausalLM(model_cfg)
        base_loader = LumoCheckpointManager(base_ckpt_dir.parent)
        base_loader.load_checkpoint(
            target=base_ckpt_dir,
            model=self.model,
            map_location=self.device,
            restore_rng=False,
            verify_integrity=False,  # Already verified above
        )
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # 2. Build SFT Datasets & DataLoaders
        self.train_ds = LumoSFTDataset(
            records=train_records,
            tokenizer=self.tokenizer,
            max_seq_len=config.max_seq_len,
            pack_sequences=config.pack_sequences,
            train_on_tool_calls=config.train_on_tool_calls,
        )
        self.val_ds = (
            LumoSFTDataset(
                records=val_records,
                tokenizer=self.tokenizer,
                max_seq_len=config.max_seq_len,
                pack_sequences=False,
                train_on_tool_calls=config.train_on_tool_calls,
            )
            if val_records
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

        self.optimizer = build_adamw_optimizer(self.model, config, self.device)  # type: ignore[arg-type]
        self.scheduler = create_warmup_cosine_scheduler(
            optimizer=self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=self.total_steps,
            min_lr_ratio=config.min_learning_rate / config.learning_rate,
        )
        self.ckpt_manager = LumoCheckpointManager(self.output_dir / "checkpoints", max_keep_last=3)
        self.tracker = TrainingMetricsTracker(self.output_dir / "sft_metrics.jsonl")
        self.use_autocast = (
            (self.device.type == "cuda" and self.precision_name in {"bf16", "fp16"})
            or (self.device.type == "cpu" and self.precision_name == "bf16")
        )
        self.train_examples_count = len(train_records)
        self.val_examples_count = len(val_records) if val_records else 0

    def _autocast_ctx(self) -> Any:
        if not self.use_autocast:
            return contextlib.nullcontext()
        return torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    @torch.no_grad()
    def evaluate(self) -> tuple[float, int, int, float]:
        if self.val_loader is None:
            raise ValueError("Cannot evaluate SFT without val_loader.")
        was_training = self.model.training
        self.model.eval()
        t0 = time.perf_counter()
        total_nll = 0.0
        total_tokens = 0
        batches = 0
        try:
            for batch in self.val_loader:
                moved = {k: v.to(self.device) for k, v in batch.items()}
                labels = moved["labels"]
                valid_tokens = int((labels[:, 1:] != -100).sum().item())
                if valid_tokens == 0:
                    continue
                with self._autocast_ctx():
                    out = self.model(
                        input_ids=moved["input_ids"],
                        attention_mask=moved["attention_mask"],
                        position_ids=moved["position_ids"],
                        document_ids=moved["document_ids"],
                        labels=labels,
                    )
                assert out.loss is not None
                total_nll += float(out.loss.detach().to(torch.float32).item()) * valid_tokens
                total_tokens += valid_tokens
                batches += 1
        finally:
            if was_training:
                self.model.train()
        return total_nll / max(1, total_tokens), batches, total_tokens, time.perf_counter() - t0

    def train(self) -> SFTReport:
        """Execute real assistant-only SFT updates and save verified SFT checkpoints."""
        seed_everything(self.config.seed, deterministic=self.config.deterministic)
        t_wall = time.perf_counter()

        repro = collect_reproducibility_record(
            seed=self.config.seed,
            deterministic=self.config.deterministic,
            training_config_hash=self.config.config_hash(),
            model_config_hash=self.model.config.config_hash(),
            model_architecture_version=self.model.config.architecture_version,
            dataset_manifest_hash=self.provenance.provenance_hash(),
            tokenizer_hash=self.tokenizer.master_sha256,
            tokenizer_version=self.tokenizer.tokenizer_version,
            hardware=self.preflight.hardware,
        )
        self.config.save(self.output_dir / "sft_config.json")
        (self.output_dir / "provenance.json").write_text(
            json.dumps(self.provenance.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        global_step = 0
        epoch = 0
        total_asst_tokens = 0
        grad_accum = self.config.gradient_accumulation_steps
        accum_count = 0
        accum_loss = 0.0
        accum_tokens = 0
        step_t0 = time.perf_counter()

        def _ckpt_meta() -> dict[str, Any]:
            return {
                "stage": "sft",
                "base_checkpoint_sha256": self.base_verification.master_sha256,
                "capability_domain": self.provenance.capability_domain,
                "dataset_manifest_hash": self.provenance.provenance_hash(),
                "tokenizer_version": self.tokenizer.tokenizer_version,
                "tokenizer_sha256": self.tokenizer.master_sha256,
                "training_config_hash": self.config.config_hash(),
                "training_config": self.config.to_dict(),
                "total_tokens_seen": total_asst_tokens,
            }

        while global_step < self.total_steps:
            for batch in self.train_loader:
                if global_step >= self.total_steps:
                    break
                moved = {k: v.to(self.device) for k, v in batch.items()}
                labels = moved["labels"]
                valid_tokens = int((labels[:, 1:] != -100).sum().item())
                if valid_tokens == 0:
                    continue

                with self._autocast_ctx():
                    out = self.model(
                        input_ids=moved["input_ids"],
                        attention_mask=moved["attention_mask"],
                        position_ids=moved["position_ids"],
                        document_ids=moved["document_ids"],
                        labels=labels,
                    )
                    assert out.loss is not None
                    scaled_loss = out.loss / float(grad_accum)

                raw_loss = float(out.loss.detach().to(torch.float32).item())
                if not math.isfinite(raw_loss):
                    raise RuntimeError(f"Non-finite SFT loss at step {global_step + 1}: {raw_loss}")
                scaled_loss.backward()

                accum_loss += raw_loss
                accum_tokens += valid_tokens
                accum_count += 1

                if accum_count < grad_accum:
                    continue

                grad_norm = (
                    float(
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=self.config.max_grad_norm
                        ).item()
                    )
                    if self.config.max_grad_norm > 0.0
                    else 0.0
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                lr_now = float(self.optimizer.param_groups[0]["lr"])
                self.scheduler.step()

                global_step += 1
                total_asst_tokens += accum_tokens
                mean_loss = accum_loss / float(accum_count)
                elapsed_step = max(1e-6, time.perf_counter() - step_t0)

                self.tracker.record_step(
                    StepMetrics(
                        step=global_step,
                        epoch=epoch,
                        train_loss=round(mean_loss, 6),
                        train_perplexity=round(safe_perplexity(mean_loss), 4),
                        grad_norm=round(grad_norm, 6),
                        learning_rate=lr_now,
                        tokens_in_step=accum_tokens,
                        total_tokens_seen=total_asst_tokens,
                        step_time_sec=round(elapsed_step, 4),
                        tokens_per_sec=round(accum_tokens / elapsed_step, 2),
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    )
                )

                accum_count = 0
                accum_loss = 0.0
                accum_tokens = 0
                step_t0 = time.perf_counter()

                is_best = False
                if self.val_loader is not None and global_step % self.config.eval_interval == 0:
                    vl, eb, et, es = self.evaluate()
                    vm = self.tracker.record_validation(global_step, epoch, vl, eb, et, es)
                    is_best = vm.is_best

                if global_step % self.config.checkpoint_interval == 0 or is_best:
                    self.ckpt_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        global_step=global_step,
                        epoch=epoch,
                        best_val_loss=self.tracker.best_val_loss,
                        is_best=is_best,
                        metadata=_ckpt_meta(),
                    )

            epoch += 1
            if self.config.max_steps is None and epoch >= self.config.num_epochs:
                break

        final_is_best = False
        if self.val_loader is not None and (
            not self.tracker.val_history or self.tracker.val_history[-1].step != global_step
        ):
            vl, eb, et, es = self.evaluate()
            vm = self.tracker.record_validation(global_step, epoch, vl, eb, et, es)
            final_is_best = vm.is_best

        if global_step > 0:
            self.ckpt_manager.save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                global_step=global_step,
                epoch=epoch,
                best_val_loss=self.tracker.best_val_loss,
                is_best=final_is_best,
                metadata=_ckpt_meta(),
            )

        report = SFTReport(
            run_name=self.config.run_name,
            status="COMPLETED",
            base_checkpoint_dir=str(Path(self.config.base_checkpoint_dir).resolve()),
            base_checkpoint_sha256=self.base_verification.master_sha256,
            provenance_hash=self.provenance.provenance_hash(),
            capability_domain=self.provenance.capability_domain,
            global_step=global_step,
            epochs_completed=epoch,
            packed_sequences=self.config.pack_sequences,
            train_examples_count=self.train_examples_count,
            val_examples_count=self.val_examples_count,
            total_assistant_tokens_trained=total_asst_tokens,
            initial_train_loss=(
                self.tracker.step_history[0].train_loss if self.tracker.step_history else None
            ),
            final_train_loss=(
                self.tracker.step_history[-1].train_loss if self.tracker.step_history else None
            ),
            best_val_loss=self.tracker.best_val_loss,
            best_val_perplexity=(
                round(safe_perplexity(self.tracker.best_val_loss), 4)
                if self.tracker.best_val_loss is not None
                else None
            ),
            elapsed_wall_sec=round(time.perf_counter() - t_wall, 4),
            reproducibility=repro.to_dict(),
            validation_history=[v.to_dict() for v in self.tracker.val_history],
        )
        report.save(self.output_dir / "sft_report.json")
        return report
