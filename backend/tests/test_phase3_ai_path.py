from __future__ import annotations

import pytest

from backend.app.ai.cognitive_pipeline import CognitiveBrainPipeline, ThinkTagStreamFilter
from backend.app.ai.long_form import LongFormGenerationState
from backend.app.rag.embedder import EmbeddingNotConfiguredError, LocalEmbeddingGenerator


def test_think_tag_stream_filter_strips_split_and_unclosed_blocks() -> None:
    flt = ThinkTagStreamFilter()
    chunks = ["Hello ", "<thi", "nk>secret chain", " of thought</th", "ink>World!"]
    emitted = "".join(flt.feed(c) for c in chunks) + flt.flush()
    assert emitted == "Hello World!"

    # Unclosed <think> tag must never leak
    assert CognitiveBrainPipeline.strip_hidden_chain_of_thought("Answer <think>hidden") == "Answer"


def test_cognitive_pipeline_does_not_fabricate_verification() -> None:
    pipe = CognitiveBrainPipeline()
    res = pipe.post_inference_verify(prompt="What is 2+2?", generated_answer="4", citations=None)
    assert res.verified is False
    assert res.confidence_score == 0.0
    assert "no_external_verification_ran" in res.uncertainty_flags


@pytest.mark.asyncio
async def test_embedder_fails_loudly_when_unconfigured() -> None:
    gen = LocalEmbeddingGenerator(base_url="")
    with pytest.raises(EmbeddingNotConfiguredError, match="EMBEDDING_NOT_CONFIGURED"):
        await gen.embed_texts(["hello world"])


def test_long_form_preserves_code_blocks_without_renumbering() -> None:
    st = LongFormGenerationState(
        session_id="s1",
        title="Code Test",
        topic="Python",
        unit="lines",
        target_count=50,
    )
    sample = "```python\ndef a():\n    return None\n\ndef b():\n    return None\n```"
    out = st.record_chunk(sample)
    assert out["clean_text"] == sample
    assert "1. " not in out["clean_text"]
    assert out["clean_text"].count("return None") == 2
