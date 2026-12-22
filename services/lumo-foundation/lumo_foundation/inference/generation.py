"""Autoregressive text generation and sampling for LUMO Pro."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F

from lumo_foundation.model import LumoProForCausalLM
from lumo_foundation.tokenizer import LumoTokenizer

FinishReason = Literal[
    "eos",
    "eot",
    "stop_sequence",
    "max_tokens",
    "context_limit",
    "cancelled",
    "timeout",
]


@dataclass
class GenerationConfig:
    """Validated decoding hyperparameters for local LUMO Pro inference."""

    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_sequences: list[str] = field(default_factory=list)
    use_kv_cache: bool = True
    timeout_sec: float | None = 60.0
    seed: int | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}.")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}.")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}.")
        if self.repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be >= 1.0, got {self.repetition_penalty}."
            )
        if self.timeout_sec is not None and self.timeout_sec <= 0.0:
            raise ValueError(f"timeout_sec must be > 0 when set, got {self.timeout_sec}.")
        for s in self.stop_sequences:
            if not isinstance(s, str) or not s:
                raise ValueError("All stop_sequences must be non-empty strings.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    """Structured result returned by LUMO Pro autoregressive generation."""

    text: str
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: FinishReason
    matched_stop_sequence: str | None
    ttft_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    used_kv_cache: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_repetition_penalty(
    logits: torch.Tensor,
    seen_token_ids: list[int],
    penalty: float,
) -> torch.Tensor:
    """Apply Keskar et al. (CTRL) repetition penalty on a 1D logits vector (vocab_size,)."""
    if penalty == 1.0 or not seen_token_ids:
        return logits
    out = logits.clone()
    unique_ids = torch.tensor(sorted(set(seen_token_ids)), dtype=torch.long, device=out.device)
    selected = out[unique_ids]
    penalized = torch.where(selected < 0.0, selected * penalty, selected / penalty)
    out[unique_ids] = penalized
    return out


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """Filter a 1D logits vector with top-k and nucleus (top-p) truncation."""
    filtered = logits.clone()
    vocab_size = filtered.shape[-1]

    if top_k > 0 and top_k < vocab_size:
        kth_val = torch.topk(filtered, k=top_k).values[-1]
        filtered = torch.where(
            filtered < kth_val,
            torch.full_like(filtered, float("-inf")),
            filtered,
        )

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_remove = cumulative_probs > top_p
        # Always keep at least the highest-probability token
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        remove_mask = torch.zeros_like(sorted_remove, dtype=torch.bool)
        remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        filtered = filtered.masked_fill(remove_mask, float("-inf"))

    return filtered


def sample_next_token(
    logits: torch.Tensor,
    seen_token_ids: list[int],
    config: GenerationConfig,
    generator: torch.Generator | None = None,
) -> int:
    """Select the next token ID from raw final-position logits."""
    work = logits.detach().to(torch.float32)
    work = apply_repetition_penalty(work, seen_token_ids, config.repetition_penalty)

    # Greedy decoding when temperature == 0.0
    if config.temperature == 0.0:
        return int(torch.argmax(work, dim=-1).item())

    work = work / float(config.temperature)
    work = apply_top_k_top_p(work, top_k=config.top_k, top_p=config.top_p)

    # Guard against degenerate all-(-inf) logits
    if not bool(torch.isfinite(work).any().item()):
        return int(torch.argmax(logits.detach().to(torch.float32), dim=-1).item())

    probs = F.softmax(work, dim=-1)
    next_tok = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_tok.item())


def _find_stop_sequence(text: str, stop_sequences: list[str]) -> tuple[int, str] | None:
    earliest_idx: int | None = None
    matched: str | None = None
    for seq in stop_sequences:
        idx = text.find(seq)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
            matched = seq
    if earliest_idx is not None and matched is not None:
        return earliest_idx, matched
    return None


@torch.no_grad()
def generate_tokens(
    model: LumoProForCausalLM,
    tokenizer: LumoTokenizer,
    prompt_ids: list[int],
    config: GenerationConfig,
    device: torch.device,
    cancel_event: threading.Event | None = None,
) -> GenerationResult:
    """Execute validated autoregressive decoding on a local LUMO Pro model.

    Supports both basic full-sequence forward decoding (`use_kv_cache=False`)
    and KV-cached incremental decoding (`use_kv_cache=True`).
    """
    config.validate()
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty.")

    max_ctx = model.config.max_position_embeddings
    prompt_len = len(prompt_ids)
    if prompt_len >= max_ctx:
        raise ValueError(
            f"Prompt length ({prompt_len} tokens) meets or exceeds model context window "
            f"({max_ctx} tokens). Shorten the prompt or conversation history."
        )

    allowed_new = min(config.max_new_tokens, max_ctx - prompt_len)
    was_training = model.training
    model.eval()

    rng_gen: torch.Generator | None = None
    if config.seed is not None:
        rng_gen = torch.Generator(device=device)
        rng_gen.manual_seed(config.seed)

    t0 = time.perf_counter()
    deadline = (t0 + config.timeout_sec) if config.timeout_sec is not None else None

    generated_ids: list[int] = []
    seen_ids: list[int] = list(prompt_ids)
    finish_reason: FinishReason = "max_tokens"
    matched_stop: str | None = None
    ttft_ms = 0.0
    past_key_values = None

    try:
        for step in range(allowed_new):
            if cancel_event is not None and cancel_event.is_set():
                finish_reason = "cancelled"
                break
            if deadline is not None and time.perf_counter() >= deadline:
                finish_reason = "timeout"
                break

            if config.use_kv_cache:
                if step == 0:
                    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                else:
                    inp = torch.tensor([[generated_ids[-1]]], dtype=torch.long, device=device)
                out = model(input_ids=inp, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
            else:
                # Baseline full-forward autoregressive decoding (no KV cache)
                full_seq = prompt_ids + generated_ids
                inp = torch.tensor([full_seq], dtype=torch.long, device=device)
                out = model(input_ids=inp, use_cache=False)

            next_logits = out.logits[0, -1, :]
            next_id = sample_next_token(
                logits=next_logits,
                seen_token_ids=seen_ids,
                config=config,
                generator=rng_gen,
            )

            if step == 0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0

            if next_id == tokenizer.eos_token_id:
                finish_reason = "eos"
                break
            if next_id == tokenizer.eot_token_id:
                finish_reason = "eot"
                break

            generated_ids.append(next_id)
            seen_ids.append(next_id)

            if config.stop_sequences:
                decoded_so_far = tokenizer.decode(generated_ids, skip_special_tokens=True)
                stop_hit = _find_stop_sequence(decoded_so_far, config.stop_sequences)
                if stop_hit is not None:
                    finish_reason = "stop_sequence"
                    matched_stop = stop_hit[1]
                    break
        else:
            if allowed_new < config.max_new_tokens:
                finish_reason = "context_limit"
    finally:
        if was_training:
            model.train()

    final_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if matched_stop is not None:
        stop_hit = _find_stop_sequence(final_text, [matched_stop])
        if stop_hit is not None:
            final_text = final_text[: stop_hit[0]]

    total_ms = (time.perf_counter() - t0) * 1000.0
    total_sec = max(1e-6, total_ms / 1000.0)
    completion_tokens = len(generated_ids)

    return GenerationResult(
        text=final_text,
        token_ids=generated_ids,
        prompt_tokens=prompt_len,
        completion_tokens=completion_tokens,
        total_tokens=prompt_len + completion_tokens,
        finish_reason=finish_reason,
        matched_stop_sequence=matched_stop,
        ttft_ms=round(ttft_ms, 2),
        total_latency_ms=round(total_ms, 2),
        tokens_per_sec=round(completion_tokens / total_sec, 2),
        used_kv_cache=config.use_kv_cache,
    )
