"""Genuine PyTorch foundation pretraining loop for LUMO Pro."""

from __future__ import annotations

import contextlib
import math
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from torch.utils.data import DataLoader

from lumo_foundation.hardware.detect import (
    evaluate_training_preflight,
    resolve_device_and_precision,
)
from lumo_foundation.model.model import LumoProForCausalLM
from lumo_foundation.tokenizer.tokenizer_loader import LumoTokenizer
from lumo_foundation.training.config import TrainingConfig
from lumo_foundation.training.metrics import (
    StepMetrics,
    TrainingMetricsTracker,
    TrainingReport,
    safe_perplexity,
)
from lumo_foundation.training.optimizer import build_adamw_optimizer
from lumo_foundation.training.reproducibility import (
    collect_reproducibility_record,
    seed_everything,
)
from lumo_foundation.training.scheduler import create_warmup_cosine_scheduler


class TrainingOOMError(RuntimeError):
    """Raised cleanly when GPU or host memory is exhausted during training."""


@runtime_checkable
class CheckpointManagerProtocol(Protocol):
    """Contract fulfilled by Phase 5 LumoCheckpointManager for atomic tensor save & resume."""

    def save_checkpoint(
        self,
        model: LumoProForCausalLM,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        global_step: int,
        epoch: int,
        best_val_loss: float | None,
        is_best: bool,
        metadata: dict[str, Any],
    ) -> Path: ...

    def load_checkpoint(
        self,
        target: str | Path,
        model: LumoProForCausalLM,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]: ...


def _build_grad_scaler(enabled: bool) -> Any:
    """Create a PyTorch 2.2+ compatible GradScaler for FP16 mixed precision."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


class LumoPretrainer:
    """Executes real causal language-model pretraining from scratch."""

    def __init__(
        self,
        model: LumoProForCausalLM,
        tokenizer: LumoTokenizer,
        train_loader: DataLoader[dict[str, torch.Tensor]],
        val_loader: DataLoader[dict[str, torch.Tensor]] | None,
        config: TrainingConfig,
        dataset_manifest_hash: str = "unrecorded",
        checkpoint_manager: CheckpointManagerProtocol | None = None,
    ) -> None:
        config.validate()
        tokenizer.validate_model_compatibility(model.config)
        if len(train_loader) == 0:
            raise ValueError("train_loader is empty; cannot start pretraining.")

        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.dataset_manifest_hash = dataset_manifest_hash
        self.checkpoint_manager = checkpoint_manager

        self.output_dir = Path(config.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._stop_requested = False

        # Hardware preflight (fails honestly if hardware is insufficient)
        self.preflight = evaluate_training_preflight(
            model_config=model.config,
            batch_size=config.batch_size,
            seq_len=config.seq_len,
            precision=config.precision,
            gradient_checkpointing=config.gradient_checkpointing,
            storage_path=self.output_dir,
            allow_cpu_training=config.allow_cpu_training,
        )
        if not self.preflight.passed:
            reasons = "; ".join(self.preflight.blocking_issues)
            raise RuntimeError(f"Hardware preflight failed: {reasons}")

        self.device, self.precision_name, self.amp_dtype = resolve_device_and_precision(
            requested_precision=config.precision,
            hardware=self.preflight.hardware,
            prefer_cpu=(not self.preflight.hardware.cuda_available),
        )

        # Verify genuine random initialization before moving/training
        self.init_verification = self.model.verify_initialization()
        self.param_report = self.model.get_parameter_report()

        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.model.to(self.device)

        steps_per_epoch = max(1, math.ceil(len(train_loader) / config.gradient_accumulation_steps))
        self.total_steps = (
            config.max_steps
            if config.max_steps is not None
            else steps_per_epoch * config.num_epochs
        )

        self.optimizer = build_adamw_optimizer(self.model, config, self.device)
        min_lr_ratio = config.min_learning_rate / config.learning_rate
        self.scheduler = create_warmup_cosine_scheduler(
            optimizer=self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=self.total_steps,
            min_lr_ratio=min_lr_ratio,
        )

        self.use_autocast = (
            (self.device.type == "cuda" and self.precision_name in {"bf16", "fp16"})
            or (self.device.type == "cpu" and self.precision_name == "bf16")
        )
        self.use_fp16_scaler = self.device.type == "cuda" and self.precision_name == "fp16"
        self.scaler = _build_grad_scaler(enabled=self.use_fp16_scaler)

        self.tracker = TrainingMetricsTracker(self.output_dir / "metrics.jsonl")
        self.global_step = 0
        self.current_epoch = 0
        self.total_tokens_seen = 0

    def _autocast_ctx(self) -> Any:
        if not self.use_autocast:
            return contextlib.nullcontext()
        return torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        non_blocking = self.device.type == "cuda" and self.config.pin_memory
        return {k: v.to(self.device, non_blocking=non_blocking) for k, v in batch.items()}

    def _compute_grad_norm(self) -> float:
        total_sq = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                n = float(p.grad.detach().to(torch.float32).norm(2).item())
                total_sq += n * n
        return math.sqrt(total_sq)

    def _build_checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "model_config": self.model.config.to_dict(),
            "model_config_hash": self.model.config.config_hash(),
            "training_config": self.config.to_dict(),
            "training_config_hash": self.config.config_hash(),
            "tokenizer_version": self.tokenizer.tokenizer_version,
            "tokenizer_sha256": self.tokenizer.master_sha256,
            "dataset_manifest_hash": self.dataset_manifest_hash,
            "total_tokens_seen": self.total_tokens_seen,
        }

    @torch.no_grad()
    def evaluate(self) -> tuple[float, int, int, float]:
        """Run exact token-weighted validation loss on held-out validation DataLoader."""
        if self.val_loader is None:
            raise ValueError("Cannot evaluate: val_loader is None.")

        was_training = self.model.training
        self.model.eval()
        t0 = time.perf_counter()

        total_nll = 0.0
        total_valid_tokens = 0
        batches_run = 0

        try:
            for batch in self.val_loader:
                moved = self._move_batch(batch)
                labels = moved["labels"]
                valid_tokens = int((labels[:, 1:] != -100).sum().item())
                if valid_tokens == 0:
                    continue

                with self._autocast_ctx():
                    out = self.model(
                        input_ids=moved["input_ids"],
                        attention_mask=moved.get("attention_mask"),
                        document_ids=moved.get("document_ids"),
                        labels=labels,
                    )
                assert out.loss is not None
                loss_val = float(out.loss.detach().to(torch.float32).item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite validation loss encountered: {loss_val}")

                total_nll += loss_val * valid_tokens
                total_valid_tokens += valid_tokens
                batches_run += 1

                if (
                    self.config.eval_max_batches is not None
                    and batches_run >= self.config.eval_max_batches
                ):
                    break
        finally:
            if was_training:
                self.model.train()

        elapsed = time.perf_counter() - t0
        mean_loss = total_nll / max(1, total_valid_tokens)
        return mean_loss, batches_run, total_valid_tokens, elapsed

    def request_stop(self) -> None:
        self._stop_requested = True

    def train(self, resume_from: str | Path | None = None) -> TrainingReport:
        """Execute real pretraining loop with gradient accumulation, validation, and safe stop."""
        seed_everything(self.config.seed, deterministic=self.config.deterministic)
        started_at_utc = datetime.now(timezone.utc).isoformat()
        wall_start = time.perf_counter()

        repro = collect_reproducibility_record(
            seed=self.config.seed,
            deterministic=self.config.deterministic,
            training_config_hash=self.config.config_hash(),
            model_config_hash=self.model.config.config_hash(),
            model_architecture_version=self.model.config.architecture_version,
            dataset_manifest_hash=self.dataset_manifest_hash,
            tokenizer_hash=self.tokenizer.master_sha256,
            tokenizer_version=self.tokenizer.tokenizer_version,
            hardware=self.preflight.hardware,
        )

        # Save run configuration snapshot
        self.config.save(self.output_dir / "training_config.json")
        self.model.config.save(self.output_dir / "model_config.json")

        # Resume state if requested
        if resume_from is not None:
            if self.checkpoint_manager is None:
                raise RuntimeError(
                    "resume_from was provided, but no CheckpointManager is attached. "
                    "Attach Phase 5 LumoCheckpointManager to resume training."
                )
            restored = self.checkpoint_manager.load_checkpoint(
                target=resume_from,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                map_location=self.device,
            )
            self.global_step = int(restored.get("global_step", 0))
            self.current_epoch = int(restored.get("epoch", 0))
            self.total_tokens_seen = int(restored.get("total_tokens_seen", 0))
            if restored.get("best_val_loss") is not None:
                self.tracker.best_val_loss = float(restored["best_val_loss"])

        # Register graceful SIGINT / SIGTERM stop handler (only on main thread)
        prev_sigint = None
        prev_sigterm = None
        installed_signals = False
        try:
            def _handle_signal(signum: int, _frame: Any) -> None:
                self._stop_requested = True

            prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
            installed_signals = True
        except ValueError:
            # Non-main thread (e.g., certain test runners)
            installed_signals = False

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        grad_accum = self.config.gradient_accumulation_steps
        accum_counter = 0
        accum_loss_sum = 0.0
        accum_tokens = 0
        step_t0 = time.perf_counter()
        no_improve_evals = 0
        termination_reason = "completed_max_steps"
        status = "COMPLETED"

        try:
            while self.global_step < self.total_steps and not self._stop_requested:
                for batch in self.train_loader:
                    if self._stop_requested or self.global_step >= self.total_steps:
                        break

                    try:
                        moved = self._move_batch(batch)
                        labels = moved["labels"]
                        valid_tokens = int((labels[:, 1:] != -100).sum().item())
                        if valid_tokens == 0:
                            continue

                        with self._autocast_ctx():
                            out = self.model(
                                input_ids=moved["input_ids"],
                                attention_mask=moved.get("attention_mask"),
                                document_ids=moved.get("document_ids"),
                                labels=labels,
                            )
                            assert out.loss is not None
                            raw_loss = out.loss
                            scaled_loss = raw_loss / float(grad_accum)

                        raw_loss_val = float(raw_loss.detach().to(torch.float32).item())
                        if not math.isfinite(raw_loss_val):
                            raise RuntimeError(
                                f"Non-finite training loss ({raw_loss_val}) at step {self.global_step + 1}."
                            )

                        if self.use_fp16_scaler:
                            self.scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                        accum_loss_sum += raw_loss_val
                        accum_tokens += valid_tokens
                        accum_counter += 1

                        if accum_counter < grad_accum:
                            continue

                        # Execute genuine optimizer parameter update
                        if self.use_fp16_scaler:
                            self.scaler.unscale_(self.optimizer)

                        if self.config.max_grad_norm > 0.0:
                            grad_norm = float(
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(),
                                    max_norm=self.config.max_grad_norm,
                                ).item()
                            )
                        else:
                            grad_norm = self._compute_grad_norm()

                        if self.use_fp16_scaler:
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            self.optimizer.step()

                        self.optimizer.zero_grad(set_to_none=True)
                        lr_now = float(self.optimizer.param_groups[0]["lr"])
                        self.scheduler.step()

                        self.global_step += 1
                        self.total_tokens_seen += accum_tokens
                        mean_step_loss = accum_loss_sum / float(accum_counter)
                        step_elapsed = max(1e-6, time.perf_counter() - step_t0)

                        step_metrics = StepMetrics(
                            step=self.global_step,
                            epoch=self.current_epoch,
                            train_loss=round(mean_step_loss, 6),
                            train_perplexity=round(safe_perplexity(mean_step_loss), 4),
                            grad_norm=round(grad_norm, 6),
                            learning_rate=lr_now,
                            tokens_in_step=accum_tokens,
                            total_tokens_seen=self.total_tokens_seen,
                            step_time_sec=round(step_elapsed, 4),
                            tokens_per_sec=round(accum_tokens / step_elapsed, 2),
                            timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        )
                        self.tracker.record_step(step_metrics)

                        # Reset accumulation window
                        accum_counter = 0
                        accum_loss_sum = 0.0
                        accum_tokens = 0
                        step_t0 = time.perf_counter()

                        # Periodic validation
                        ran_eval_is_best = False
                        if (
                            self.val_loader is not None
                            and self.global_step % self.config.eval_interval == 0
                        ):
                            val_loss, ev_b, ev_tok, ev_sec = self.evaluate()
                            vm = self.tracker.record_validation(
                                step=self.global_step,
                                epoch=self.current_epoch,
                                val_loss=val_loss,
                                eval_batches=ev_b,
                                eval_tokens=ev_tok,
                                eval_time_sec=ev_sec,
                            )
                            ran_eval_is_best = vm.is_best
                            if vm.is_best:
                                no_improve_evals = 0
                            else:
                                no_improve_evals += 1

                            if (
                                self.config.early_stopping_patience is not None
                                and no_improve_evals >= self.config.early_stopping_patience
                            ):
                                termination_reason = "early_stopping_triggered"
                                self._stop_requested = True

                        # Periodic checkpointing (delegated to Phase 5 CheckpointManager)
                        if (
                            self.checkpoint_manager is not None
                            and (
                                self.global_step % self.config.checkpoint_interval == 0
                                or ran_eval_is_best
                            )
                        ):
                            self.checkpoint_manager.save_checkpoint(
                                model=self.model,
                                optimizer=self.optimizer,
                                scheduler=self.scheduler,
                                global_step=self.global_step,
                                epoch=self.current_epoch,
                                best_val_loss=self.tracker.best_val_loss,
                                is_best=ran_eval_is_best,
                                metadata=self._build_checkpoint_metadata(),
                            )

                    except Exception as exc:
                        if _is_oom_error(exc):
                            if self.device.type == "cuda":
                                torch.cuda.empty_cache()
                            self.optimizer.zero_grad(set_to_none=True)
                            raise TrainingOOMError(
                                f"Out of memory at step {self.global_step + 1} "
                                f"(batch_size={self.config.batch_size}, seq_len={self.config.seq_len}). "
                                "Reduce batch_size, increase gradient_accumulation_steps, or enable gradient_checkpointing."
                            ) from exc
                        raise

                self.current_epoch += 1
                if self.config.max_steps is None and self.current_epoch >= self.config.num_epochs:
                    termination_reason = "completed_epochs"
                    break

            if self._stop_requested and termination_reason == "completed_max_steps":
                status = "STOPPED_SAFELY"
                termination_reason = "graceful_stop_signal"

            # Final validation pass if none ran on the final step
            final_is_best = False
            if self.val_loader is not None and (
                not self.tracker.val_history
                or self.tracker.val_history[-1].step != self.global_step
            ):
                val_loss, ev_b, ev_tok, ev_sec = self.evaluate()
                vm = self.tracker.record_validation(
                    step=self.global_step,
                    epoch=self.current_epoch,
                    val_loss=val_loss,
                    eval_batches=ev_b,
                    eval_tokens=ev_tok,
                    eval_time_sec=ev_sec,
                )
                final_is_best = vm.is_best

            # Final checkpoint save if a CheckpointManager is attached
            if self.checkpoint_manager is not None and self.global_step > 0:
                self.checkpoint_manager.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    global_step=self.global_step,
                    epoch=self.current_epoch,
                    best_val_loss=self.tracker.best_val_loss,
                    is_best=final_is_best,
                    metadata=self._build_checkpoint_metadata(),
                )
        finally:
            if installed_signals:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

        elapsed_wall = round(time.perf_counter() - wall_start, 4)
        initial_loss = self.tracker.step_history[0].train_loss if self.tracker.step_history else None
        final_loss = self.tracker.step_history[-1].train_loss if self.tracker.step_history else None

        report = TrainingReport(
            run_name=self.config.run_name,
            status=status,
            termination_reason=termination_reason,
            global_step=self.global_step,
            epochs_completed=self.current_epoch,
            total_tokens_seen=self.total_tokens_seen,
            initial_train_loss=initial_loss,
            final_train_loss=final_loss,
            best_val_loss=self.tracker.best_val_loss,
            best_val_perplexity=(
                round(safe_perplexity(self.tracker.best_val_loss), 4)
                if self.tracker.best_val_loss is not None
                else None
            ),
            best_val_step=self.tracker.best_val_step,
            elapsed_wall_sec=elapsed_wall,
            started_at_utc=started_at_utc,
            finished_at_utc=datetime.now(timezone.utc).isoformat(),
            model_parameter_report=self.param_report.to_dict(),
            initialization_verification=self.init_verification,
            preflight_report=self.preflight.to_dict(),
            reproducibility=repro.to_dict(),
            step_history_count=len(self.tracker.step_history),
            validation_history=[v.to_dict() for v in self.tracker.val_history],
        )
        report.save(self.output_dir / "training_report.json")
        return report
