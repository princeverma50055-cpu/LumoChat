
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PhysicalKVBlock:
    block_id: int
    block_size: int = 16
    ref_count: int = 0
    prefix_hash: Optional[str] = None
    token_ids: List[int] = field(default_factory=list)
    last_accessed_ts: float = field(default_factory=time.time)

    @property
    def is_full(self) -> bool:
        return len(self.token_ids) >= self.block_size


class PagedKVCacheManager:
    """
    Logical paged KV-cache block manager.

    Provides prefix sharing, sequence branching and
    copy-on-write token block management.

    Note: This manages token metadata, not actual GPU KV tensors.
    """

    def __init__(
        self,
        num_physical_blocks: int = 256,
        block_size: int = 16,
    ) -> None:
        if num_physical_blocks < 4:
            raise ValueError("At least 4 physical blocks are required.")

        if block_size < 4:
            raise ValueError("Block size must be at least 4.")

        self.num_physical_blocks = num_physical_blocks
        self.block_size = block_size

        self.physical_blocks: Dict[int, PhysicalKVBlock] = {
            block_id: PhysicalKVBlock(
                block_id=block_id,
                block_size=self.block_size,
            )
            for block_id in range(self.num_physical_blocks)
        }

        self.free_block_ids: List[int] = list(
            range(self.num_physical_blocks)
        )

        self.prefix_hash_table: Dict[str, int] = {}
        self.sequence_block_tables: Dict[str, List[int]] = {}

        self.prefix_cache_hits = 0
        self.total_block_allocations = 0

    def allocate_sequence(
        self,
        seq_id: str,
        prompt_token_ids: List[int],
    ) -> List[int]:
        if seq_id in self.sequence_block_tables:
            raise ValueError(
                f"Sequence {seq_id!r} already exists. "
                "Free it before allocating again."
            )

        block_table: List[int] = []
        parent_hash = "ROOT"

        for offset in range(
            0,
            len(prompt_token_ids),
            self.block_size,
        ):
            chunk = prompt_token_ids[
                offset:offset + self.block_size
            ]

            is_full_chunk = len(chunk) == self.block_size

            chunk_hash = (
                self._compute_chained_hash(parent_hash, chunk)
                if is_full_chunk
                else None
            )

            cached_bid = (
                self.prefix_hash_table.get(chunk_hash)
                if chunk_hash
                else None
            )

            if cached_bid is not None:
                block = self.physical_blocks[cached_bid]

                if block.ref_count == 0:
                    if cached_bid in self.free_block_ids:
                        self.free_block_ids.remove(cached_bid)

                block.ref_count += 1
                block.last_accessed_ts = time.time()

                block_table.append(cached_bid)
                self.prefix_cache_hits += 1
                parent_hash = chunk_hash

            else:
                block_id = self._acquire_physical_block()
                block = self.physical_blocks[block_id]

                block.ref_count = 1
                block.token_ids = list(chunk)
                block.prefix_hash = chunk_hash
                block.last_accessed_ts = time.time()

                if chunk_hash:
                    self.prefix_hash_table[chunk_hash] = block_id
                    parent_hash = chunk_hash

                block_table.append(block_id)

        self.sequence_block_tables[seq_id] = block_table

        return list(block_table)

    def append_generated_token(
        self,
        seq_id: str,
        token_id: int,
    ) -> int:
        if seq_id not in self.sequence_block_tables:
            self.sequence_block_tables[seq_id] = []

        table = self.sequence_block_tables[seq_id]

        if (
            not table
            or self.physical_blocks[table[-1]].is_full
        ):
            new_bid = self._acquire_physical_block()
            block = self.physical_blocks[new_bid]

            block.ref_count = 1
            block.token_ids = [token_id]
            block.prefix_hash = None
            block.last_accessed_ts = time.time()

            table.append(new_bid)

            return new_bid

        tail_bid = table[-1]
        tail_block = self.physical_blocks[tail_bid]

        if tail_block.ref_count > 1:
            tail_block.ref_count -= 1

            cow_bid = self._acquire_physical_block()
            cow_block = self.physical_blocks[cow_bid]

            cow_block.ref_count = 1
            cow_block.token_ids = (
                list(tail_block.token_ids) + [token_id]
            )

            cow_block.prefix_hash = None
            cow_block.last_accessed_ts = time.time()

            table[-1] = cow_bid

            return cow_bid

        tail_block.token_ids.append(token_id)
        tail_block.last_accessed_ts = time.time()

        return tail_bid

    def fork_sequence_cow(
        self,
        parent_seq_id: str,
        child_seq_id: str,
    ) -> List[int]:
        if child_seq_id in self.sequence_block_tables:
            raise ValueError(
                f"Sequence {child_seq_id!r} already exists."
            )

        if parent_seq_id not in self.sequence_block_tables:
            raise KeyError(
                f"Parent sequence {parent_seq_id!r} does not exist."
            )

        parent_table = self.sequence_block_tables[parent_seq_id]

        for block_id in parent_table:
            self.physical_blocks[block_id].ref_count += 1

        self.sequence_block_tables[child_seq_id] = list(parent_table)

        return list(parent_table)

    def free_sequence(self, seq_id: str) -> None:
        table = self.sequence_block_tables.pop(seq_id, [])

        for block_id in table:
            block = self.physical_blocks[block_id]

            block.ref_count = max(
                0,
                block.ref_count - 1,
            )

            if (
                block.ref_count == 0
                and block_id not in self.free_block_ids
            ):
                self.free_block_ids.append(block_id)

    def get_cache_metrics(self) -> Dict[str, float | int]:
        active_blocks = sum(
            1
            for block in self.physical_blocks.values()
            if block.ref_count > 0
        )

        return {
            "total_physical_blocks": self.num_physical_blocks,
            "active_blocks": active_blocks,
            "free_blocks": len(self.free_block_ids),
            "utilization_pct": round(
                (
                    active_blocks
                    / float(self.num_physical_blocks)
                ) * 100.0,
                2,
            ),
            "prefix_cache_hits": self.prefix_cache_hits,
            "total_allocations": self.total_block_allocations,
        }

    def _acquire_physical_block(self) -> int:
        if not self.free_block_ids:
            raise MemoryError(
                "Out of physical KV cache blocks."
            )

        unhashed = [
            block_id
            for block_id in self.free_block_ids
            if self.physical_blocks[block_id].prefix_hash is None
        ]

        if unhashed:
            victim = unhashed[0]
        else:
            victim = min(
                self.free_block_ids,
                key=lambda block_id: (
                    self.physical_blocks[block_id].last_accessed_ts
                ),
            )

        self.free_block_ids.remove(victim)

        block = self.physical_blocks[victim]

        old_hash = block.prefix_hash

        if old_hash:
            self.prefix_hash_table.pop(old_hash, None)

        block.token_ids.clear()
        block.prefix_hash = None
        block.ref_count = 0
        block.last_accessed_ts = time.time()

        self.total_block_allocations += 1

        return victim

    @staticmethod
    def _compute_chained_hash(
        parent_hash: str,
        token_chunk: List[int],
    ) -> str:
        payload = (
            f"{parent_hash}:"
            f"{','.join(str(token) for token in token_chunk)}"
        ).encode("utf-8")

        return hashlib.sha256(payload).hexdigest()[:24]
