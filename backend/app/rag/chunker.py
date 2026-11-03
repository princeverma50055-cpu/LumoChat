import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

@dataclass
class SemanticChunk:
    chunk_index: int
    content: str
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)

class SemanticChunker:
    def __init__(
        self,
        chunk_size_tokens: int = 512,
        chunk_overlap_tokens: int = 64,
    ):
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens")
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.max_chars = chunk_size_tokens * 4
        self.overlap_chars = chunk_overlap_tokens * 4

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text.strip()) // 4)

    def chunk_document(
        self, text: str, base_metadata: Dict[str, Any] | None = None
    ) -> List[SemanticChunk]:
        cleaned = text.strip()
        if not cleaned:
            return []

        segments = self._recursive_split(cleaned)
        chunks: List[SemanticChunk] = []
        current_buffer = ""
        idx = 0

        for seg in segments:
            candidate = f"{current_buffer}\n\n{seg}".strip() if current_buffer else seg
            if len(candidate) <= self.max_chars:
                current_buffer = candidate
            else:
                if current_buffer:
                    chunks.append(self._build_chunk(idx, current_buffer, base_metadata))
                    idx += 1
                    overlap_tail = current_buffer[-self.overlap_chars :].strip()
                    current_buffer = f"{overlap_tail}\n\n{seg}".strip() if overlap_tail else seg
                else:
                    # Segment itself exceeds max_chars; slice by character window
                    for pos in range(0, len(seg), self.max_chars - self.overlap_chars):
                        window = seg[pos : pos + self.max_chars].strip()
                        if window:
                            chunks.append(self._build_chunk(idx, window, base_metadata))
                            idx += 1
                    current_buffer = ""

        if current_buffer:
            chunks.append(self._build_chunk(idx, current_buffer, base_metadata))

        return chunks

    def _recursive_split(self, text: str) -> List[str]:
        # Split on double newlines or Markdown headings first
        blocks = re.split(r"\n{2,}|(?=\n#{1,6}\s)", text)
        refined: List[str] = []
        for block in blocks:
            b = block.strip()
            if not b:
                continue
            if len(b) <= self.max_chars:
                refined.append(b)
            else:
                # Split oversized paragraph on sentence boundaries
                sentences = re.split(r"(?<=[.!?])\s+", b)
                refined.extend(s.strip() for s in sentences if s.strip())
        return refined

    def _build_chunk(
        self,
        index: int,
        content: str,
        base_metadata: Dict[str, Any] | None,
    ) -> SemanticChunk:
        meta = dict(base_metadata) if base_metadata else {}
        meta["char_length"] = len(content)
        return SemanticChunk(
            chunk_index=index,
            content=content,
            token_count=self.estimate_tokens(content),
            metadata=meta,
        )

semantic_chunker = SemanticChunker()
