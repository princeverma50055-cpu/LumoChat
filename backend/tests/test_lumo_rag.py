import math
import pytest

from app.rag.chunker import SemanticChunker
from app.rag.embedder import EMBEDDING_DIM, LocalEmbeddingGenerator
from app.rag.parser import MultiFormatDocumentParser

def test_multiformat_parser_and_sha256_hash():
    parser = MultiFormatDocumentParser()
    raw_md = b"# LUMO Architecture\n\nLUMO uses PostgreSQL with pgvector HNSW indexing."
    doc1 = parser.parse_bytes("architecture.md", raw_md, mime_type="text/markdown")
    doc2 = parser.parse_bytes("copy.md", raw_md, mime_type="text/markdown")

    assert doc1.content_hash == doc2.content_hash
    assert "LUMO uses PostgreSQL" in doc1.text
    assert doc1.metadata["format"] == "md"

    raw_csv = b"model,context_window\nlumo-7b-instruct,32768\nlumo-coder-14b,65536\n"
    csv_doc = parser.parse_bytes("models.csv", raw_csv, mime_type="text/csv")
    assert "lumo-7b-instruct | 32768" in csv_doc.text
    assert csv_doc.metadata["row_count"] == 3

def test_semantic_chunker_overlap_and_bounds():
    chunker = SemanticChunker(chunk_size_tokens=32, chunk_overlap_tokens=8)
    long_text = "\n\n".join(
        [f"Paragraph {i}: LUMO provides private self-hosted AI inference and vector search." for i in range(12)]
    )
    chunks = chunker.chunk_document(long_text, base_metadata={"doc": "spec.md"})
    assert len(chunks) >= 3
    for idx, c in enumerate(chunks):
        assert c.chunk_index == idx
        assert c.token_count >= 1
        assert c.metadata["doc"] == "spec.md"

@pytest.mark.asyncio
async def test_local_embedding_generator_1536_l2_normalized():
    embedder = LocalEmbeddingGenerator()
    v1 = embedder.deterministic_embed("PostgreSQL pgvector HNSW cosine distance")
    v2 = embedder.deterministic_embed("PostgreSQL pgvector HNSW cosine distance")
    v3 = embedder.deterministic_embed("Completely unrelated culinary recipe for pasta")

    assert len(v1) == EMBEDDING_DIM
    assert v1 == v2

    # Check unit L2 norm
    l2_norm = math.sqrt(sum(x * x for x in v1))
    assert abs(l2_norm - 1.0) < 1e-3

    # Identical text has cosine similarity ~1.0; unrelated text has lower similarity
    cos_same = sum(a * b for a, b in zip(v1, v2))
    cos_diff = sum(a * b for a, b in zip(v1, v3))
    assert cos_same > cos_diff
