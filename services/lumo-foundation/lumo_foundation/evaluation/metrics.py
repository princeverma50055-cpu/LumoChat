"""Held-out language modeling metrics, repetition analysis, and resource profiling."""

from __future__ import annotations

import math
import re
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader

from lumo_foundation.model import LumoProForCausalLM
from lumo_foundation.training.metrics import safe_perplexity

_TOKEN_WORD_RE = re.compile(r"[\w\u0900-\u0D7F]+", re.UNICODE)


@dataclass(frozen=True)
class LanguageModelingMetrics:
    """Exact token-weighted held-out language-modeling evaluation metrics."""

    eval_loss: float
    perplexity: float
    top1_token_accuracy: float
    top5_token_accuracy: float
    tokens_evaluated: int
    batches_evaluated: int
    eval_wall_sec: float
    eval_tokens_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RepetitionStats:
    """Lexical diversity and n-gram repetition diagnostics for generated text."""

    word_count: int
    distinct_1: float
    distinct_2: float
    trigram_repetition_rate: float
    max_consecutive_word_repeat: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PerformanceProfile:
    """Measured inference latency, throughput, and memory consumption."""

    device: str
    prompts_profiled: int
    total_generated_tokens: int
    mean_ttft_ms: float
    mean_ms_per_token: float
    throughput_tokens_per_sec: float
    peak_process_rss_mb: float | None
    peak_cuda_memory_mb: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_peak_memory_mb(device: torch.device) -> tuple[float | None, float | None]:
    """Measure process peak RSS (MB) and CUDA peak allocated memory (MB) honestly."""
    rss_mb: float | None = None
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # macOS reports ru_maxrss in bytes; Linux reports in kilobytes
        if sys.platform == "darwin":
            rss_mb = round(usage.ru_maxrss / (1024.0 * 1024.0), 2)
        else:
            rss_mb = round(usage.ru_maxrss / 1024.0, 2)
    except Exception:
        rss_mb = None

    cuda_mb: float | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            cuda_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        except Exception:
            cuda_mb = None

    return rss_mb, cuda_mb


def compute_repetition_stats(text: str) -> RepetitionStats:
    """Compute distinct-1, distinct-2, trigram repetition rate, and consecutive repeats."""
    words = [w.lower() for w in _TOKEN_WORD_RE.findall(text)]
    n = len(words)
    if n == 0:
        return RepetitionStats(
            word_count=0,
            distinct_1=0.0,
            distinct_2=0.0,
            trigram_repetition_rate=0.0,
            max_consecutive_word_repeat=0,
        )

    distinct_1 = len(set(words)) / float(n)

    if n >= 2:
        bigrams = [(words[i], words[i + 1]) for i in range(n - 1)]
        distinct_2 = len(set(bigrams)) / float(len(bigrams))
    else:
        distinct_2 = 1.0

    if n >= 3:
        trigrams = [(words[i], words[i + 1], words[i + 2]) for i in range(n - 2)]
        counts = Counter(trigrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        trigram_rep = repeated / float(len(trigrams))
    else:
        trigram_rep = 0.0

    max_run = 1
    current_run = 1
    for i in range(1, n):
        if words[i] == words[i - 1]:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 1

    return RepetitionStats(
        word_count=n,
        distinct_1=round(distinct_1, 4),
        distinct_2=round(distinct_2, 4),
        trigram_repetition_rate=round(trigram_rep, 4),
        max_consecutive_word_repeat=max_run,
    )


@torch.no_grad()
def evaluate_language_modeling(
    model: LumoProForCausalLM,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    max_batches: int | None = None,
) -> LanguageModelingMetrics:
    """Evaluate held-out loss, perplexity, Top-1, and Top-5 token prediction accuracy."""
    was_training = model.training
    model.eval()
    t0 = time.perf_counter()

    total_nll = 0.0
    total_tokens = 0
    total_top1 = 0
    total_top5 = 0
    batches = 0

    try:
        for batch in dataloader:
            if max_batches is not None and batches >= max_batches:
                break

            moved = {k: v.to(device) for k, v in batch.items()}
            labels = moved["labels"]
            shift_labels = labels[:, 1:]
            valid_mask = shift_labels != -100
            valid_count = int(valid_mask.sum().item())
            if valid_count == 0:
                continue

            out = model(
                input_ids=moved["input_ids"],
                attention_mask=moved.get("attention_mask"),
                document_ids=moved.get("document_ids"),
                labels=labels,
            )
            assert out.loss is not None
            loss_val = float(out.loss.detach().to(torch.float32).item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite evaluation loss encountered: {loss_val}")

            shift_logits = out.logits[:, :-1, :].detach().to(torch.float32)
            flat_logits = shift_logits[valid_mask]
            flat_targets = shift_labels[valid_mask]

            # Top-1 accuracy
            top1_preds = flat_logits.argmax(dim=-1)
            total_top1 += int((top1_preds == flat_targets).sum().item())

            # Top-5 accuracy (clamped to vocab_size for tiny test vocabularies)
            k = min(5, flat_logits.shape[-1])
            top5_preds = flat_logits.topk(k=k, dim=-1).indices
            in_top5 = (top5_preds == flat_targets.unsqueeze(-1)).any(dim=-1)
            total_top5 += int(in_top5.sum().item())

            total_nll += loss_val * valid_count
            total_tokens += valid_count
            batches += 1
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        raise ValueError("Held-out evaluation DataLoader yielded zero valid target tokens.")

    elapsed = max(1e-6, time.perf_counter() - t0)
    mean_loss = total_nll / float(total_tokens)

    return LanguageModelingMetrics(
        eval_loss=round(mean_loss, 6),
        perplexity=round(safe_perplexity(mean_loss), 4),
        top1_token_accuracy=round(total_top1 / float(total_tokens), 4),
        top5_token_accuracy=round(total_top5 / float(total_tokens), 4),
        tokens_evaluated=total_tokens,
        batches_evaluated=batches,
        eval_wall_sec=round(elapsed, 4),
        eval_tokens_per_sec=round(total_tokens / elapsed, 2),
    )
