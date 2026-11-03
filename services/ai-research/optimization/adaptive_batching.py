from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List


@dataclass
class SequenceState:
    request_id: str
    prompt_tokens: List[int]
    max_new_tokens: int
    prefilled_tokens: int = 0
    generated_tokens: List[int] = field(default_factory=list)

    @property
    def is_prefill_complete(self) -> bool:
        return self.prefilled_tokens >= len(self.prompt_tokens)

    @property
    def is_finished(self) -> bool:
        return self.is_prefill_complete and len(self.generated_tokens) >= self.max_new_tokens


@dataclass
class IterationBatchSchedule:
    step_id: int
    decode_request_ids: List[str]
    prefill_chunks: Dict[str, int]  # request_id -> number of prefill tokens scheduled this step
    total_scheduled_tokens: int
    decode_tokens_count: int
    prefill_tokens_count: int


class ContinuousBatchingEngine:
    """
    Iteration-level continuous batcher with Sarathi-Serve chunked prefill budgeting.
    """

    def __init__(
        self,
        max_tokens_per_iteration: int = 512,
        max_concurrent_sequences: int = 32,
        prefill_chunk_size: int = 128,
    ) -> None:
        self.max_tokens_per_iter = max(16, max_tokens_per_iteration)
        self.max_concurrent_seqs = max(1, max_concurrent_sequences)
        self.prefill_chunk_size = max(8, prefill_chunk_size)

        self.waiting_queue: Deque[SequenceState] = deque()
        self.running_sequences: Dict[str, SequenceState] = {}
        self.completed_sequences: Dict[str, SequenceState] = {}
        self.step_counter: int = 0

    def add_request(
        self, request_id: str, prompt_tokens: List[int], max_new_tokens: int = 64
    ) -> SequenceState:
        seq = SequenceState(
            request_id=request_id,
            prompt_tokens=list(prompt_tokens),
            max_new_tokens=max(1, max_new_tokens),
        )
        self.waiting_queue.append(seq)
        return seq

    def step_iteration(self) -> IterationBatchSchedule:
        """Schedules one forward-pass iteration mixing active decodes and chunked prefills."""
        self.step_counter += 1

        # Admit waiting sequences up to concurrency limit
        while (
            self.waiting_queue
            and len(self.running_sequences) < self.max_concurrent_seqs
        ):
            seq = self.waiting_queue.popleft()
            self.running_sequences[seq.request_id] = seq

        token_budget = self.max_tokens_per_iter
        decode_ids: List[str] = []
        prefill_allocations: Dict[str, int] = {}

        # 1. Prioritize 1 token per active decode sequence to protect Inter-Token Latency (ITL)
        for req_id, seq in list(self.running_sequences.items()):
            if seq.is_prefill_complete and token_budget >= 1:
                decode_ids.append(req_id)
                token_budget -= 1
                seq.generated_tokens.append(101)  # Simulated emitted token ID

        # 2. Fill remaining iteration token budget with chunked prefills
        for req_id, seq in list(self.running_sequences.items()):
            if token_budget <= 0:
                break
            if not seq.is_prefill_complete:
                remaining_prompt = len(seq.prompt_tokens) - seq.prefilled_tokens
                chunk = min(remaining_prompt, self.prefill_chunk_size, token_budget)
                if chunk > 0:
                    seq.prefilled_tokens += chunk
                    prefill_allocations[req_id] = chunk
                    token_budget -= chunk
                    # If prefill finished on this chunk, emit first token
                    if seq.is_prefill_complete:
                        seq.generated_tokens.append(100)

        # 3. Retire finished sequences immediately at iteration boundary
        for req_id, seq in list(self.running_sequences.items()):
            if seq.is_finished:
                self.completed_sequences[req_id] = self.running_sequences.pop(req_id)

        decode_count = len(decode_ids)
        prefill_count = sum(prefill_allocations.values())
        return IterationBatchSchedule(
            step_id=self.step_counter,
            decode_request_ids=decode_ids,
            prefill_chunks=prefill_allocations,
            total_scheduled_tokens=decode_count + prefill_count,
            decode_tokens_count=decode_count,
            prefill_tokens_count=prefill_count,
        )
