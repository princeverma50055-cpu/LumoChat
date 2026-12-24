"""UTF-8 safe streaming generation with stop-sequence tail buffering for LUMO Pro."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import torch

from lumo_foundation.inference.generation import (
    FinishReason,
    GenerationConfig,
    sample_next_token,
)
from lumo_foundation.model import LumoProForCausalLM
from lumo_foundation.tokenizer import LumoTokenizer


@dataclass(frozen=True)
class StreamChunk:
    """Single incremental streaming event yielded by LumoInferenceEngine.generate_stream."""

    delta: str
    token_id: int | None
    done: bool
    finish_reason: FinishReason | None = None
    matched_stop_sequence: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StopSequenceBuffer:
    """Holds back only the exact trailing suffix that could start a configured stop sequence."""

    def __init__(self, stop_sequences: list[str]) -> None:
        self.stop_sequences = [s for s in stop_sequences if s]
        self.max_stop_len = max((len(s) for s in self.stop_sequences), default=0)
        self._buffer = ""

    def _longest_partial_prefix_holdback(self) -> int:
        max_check = min(len(self._buffer), max(0, self.max_stop_len - 1))
        for k in range(max_check, 0, -1):
            suffix = self._buffer[-k:]
            if any(seq.startswith(suffix) for seq in self.stop_sequences):
                return k
        return 0

    def push(self, new_text: str) -> tuple[str, str | None]:
        """Append new decoded text and return (safe_text_to_emit, matched_stop_or_None)."""
        if not new_text:
            return "", None
        self._buffer += new_text

        if not self.stop_sequences:
            out = self._buffer
            self._buffer = ""
            return out, None

        earliest_idx: int | None = None
        matched: str | None = None
        for seq in self.stop_sequences:
            idx = self._buffer.find(seq)
            if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                earliest_idx = idx
                matched = seq

        if earliest_idx is not None and matched is not None:
            safe_prefix = self._buffer[:earliest_idx]
            self._buffer = ""
            return safe_prefix, matched

        # Hold back only the exact longest suffix that matches a prefix of any stop sequence
        holdback = self._longest_partial_prefix_holdback()
        if len(self._buffer) > holdback:
            emit_len = len(self._buffer) - holdback
            safe = self._buffer[:emit_len]
            self._buffer = self._buffer[emit_len:]
            return safe, None
        return "", None

    def flush(self) -> str:
        """Flush remaining buffered text when generation ends without hitting a stop sequence."""
        rem = self._buffer
        self._buffer = ""
        return rem


@torch.no_grad()
def stream_generate_tokens(
    model: LumoProForCausalLM,
    tokenizer: LumoTokenizer,
    prompt_ids: list[int],
    config: GenerationConfig,
    device: torch.device,
    cancel_event: threading.Event | None = None,
) -> Iterator[StreamChunk]:
    """Stream incremental UTF-8 safe text deltas from our local LUMO Pro model."""
    config.validate()
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty.")

    max_ctx = model.config.max_position_embeddings
    prompt_len = len(prompt_ids)
    if prompt_len >= max_ctx:
        raise ValueError(
            f"Prompt length ({prompt_len} tokens) meets or exceeds model context window "
            f"({max_ctx} tokens)."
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
    stop_buf = StopSequenceBuffer(config.stop_sequences)
    emitted_decoded_len = 0
    past_key_values = None
    finish_reason: FinishReason = "max_tokens"
    matched_stop: str | None = None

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
                inp = torch.tensor([prompt_ids + generated_ids], dtype=torch.long, device=device)
                out = model(input_ids=inp, use_cache=False)

            next_id = sample_next_token(
                logits=out.logits[0, -1, :],
                seen_token_ids=seen_ids,
                config=config,
                generator=rng_gen,
            )

            if next_id == tokenizer.eos_token_id:
                finish_reason = "eos"
                break
            if next_id == tokenizer.eot_token_id:
                finish_reason = "eot"
                break

            generated_ids.append(next_id)
            seen_ids.append(next_id)

            # Cumulative decode avoids emitting broken UTF-8 bytes mid-Devanagari/emoji character
            full_decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
            if full_decoded.endswith("\ufffd"):
                continue

            raw_delta = full_decoded[emitted_decoded_len:]
            emitted_decoded_len = len(full_decoded)

            safe_delta, hit = stop_buf.push(raw_delta)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            if safe_delta:
                yield StreamChunk(
                    delta=safe_delta,
                    token_id=next_id,
                    done=False,
                    prompt_tokens=prompt_len,
                    completion_tokens=len(generated_ids),
                    elapsed_ms=elapsed,
                )

            if hit is not None:
                finish_reason = "stop_sequence"
                matched_stop = hit
                break
        else:
            if allowed_new < config.max_new_tokens:
                finish_reason = "context_limit"

        # Flush any trailing buffered characters (when not terminated by a stop sequence)
        trailing = stop_buf.flush()
        elapsed_final = round((time.perf_counter() - t0) * 1000.0, 2)
        yield StreamChunk(
            delta=trailing,
            token_id=None,
            done=True,
            finish_reason=finish_reason,
            matched_stop_sequence=matched_stop,
            prompt_tokens=prompt_len,
            completion_tokens=len(generated_ids),
            elapsed_ms=elapsed_final,
        )
    finally:
        if was_training:
            model.train()
