"""End-to-end tests for LUMO Pro's dataset engineering and tokenized shard pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lumo_foundation.data import (
    CleaningConfig,
    ContaminationGuard,
    DatasetMixtureConfig,
    DatasetPolicyError,
    DatasetSourceSpec,
    ExactDeduplicator,
    MinHashNearDeduplicator,
    PreparationConfig,
    RawDocument,
    assess_quality,
    clean_document,
    create_pretraining_dataloaders,
    prepare_tokenized_corpus,
    validate_source_permission,
)
from lumo_foundation.model import LumoProForCausalLM, get_preset_config
from lumo_foundation.tokenizer import (
    LumoTokenizer,
    TokenizerTrainingConfig,
    train_lumo_tokenizer,
)


def test_license_and_permission_enforcement() -> None:
    bad_unknown_license = DatasetSourceSpec(
        source_name="unverified_scrape",
        origin="https://example.com",
        license="unknown",
        permission_status="approved",
        language="english",
        category="general_knowledge",
        collection_date="2026-12-21",
        file_path="raw.jsonl",
    )
    with pytest.raises(DatasetPolicyError, match="unknown or disallowed"):
        validate_source_permission(bad_unknown_license)

    bad_pending = DatasetSourceSpec(
        source_name="pending_ds",
        origin="local://notes",
        license="CC-BY-4.0",
        permission_status="pending",
        language="english",
        category="educational",
        collection_date="2026-12-21",
        file_path="raw.jsonl",
    )
    with pytest.raises(DatasetPolicyError, match="permission_status"):
        validate_source_permission(bad_pending)

    approved_spec = DatasetSourceSpec(
        source_name="open_edu",
        origin="local://open_edu",
        license="CC-BY-4.0",
        permission_status="approved",
        language="hinglish",
        category="educational",
        collection_date="2026-12-21",
        file_path="raw.jsonl",
    )
    validate_source_permission(approved_spec)

    reviewed_spec = DatasetSourceSpec(
        source_name="reviewed_notes",
        origin="local://internal_notes",
        license="Owner-Authored",
        permission_status="explicit_review_approved",
        language="hindi",
        category="hindi",
        collection_date="2026-12-21",
        file_path="raw.jsonl",
        reviewer="Prince Verma",
    )
    validate_source_permission(reviewed_spec)


def test_cleaning_pii_redaction_and_code_preservation() -> None:
    prose_doc = RawDocument(
        doc_id="p1",
        text=(
            "<p>Hello! Contact me at student@example.com or +91 9876543210. "
            "My PAN is ABCDE1234F and server IP is 192.168.1.45.</p>\n"
            "All rights reserved.\n"
        ),
        source_name="notes",
        language="english",
        category="general_knowledge",
    )
    cleaned, reason = clean_document(prose_doc)
    assert reason is None and cleaned is not None
    assert "[REDACTED_EMAIL]" in cleaned.text
    assert "[REDACTED_PHONE]" in cleaned.text
    assert "[REDACTED_PAN]" in cleaned.text
    assert "[REDACTED_IP]" in cleaned.text
    assert "All rights reserved" not in cleaned.text
    assert "<p>" not in cleaned.text

    # Code indentation and symbols MUST be preserved
    code_text = "def add(a: int, b: int) -> int:\n    # Preserve indent & symbols: a + b >= 0\n    return a + b"
    code_doc = RawDocument(
        doc_id="c1",
        text=code_text,
        source_name="code_samples",
        language="code",
        category="programming",
    )
    cleaned_code, code_reason = clean_document(code_doc)
    assert code_reason is None and cleaned_code is not None
    assert "    return a + b" in cleaned_code.text
    assert cleaned_code.detected_language == "code"
    qa = assess_quality(cleaned_code)
    assert qa.passed is True


def test_exact_near_dedup_and_contamination_guard() -> None:
    exact = ExactDeduplicator()
    assert exact.is_duplicate_or_add("LUMO Pro builds an independent foundation model.") is False
    assert exact.is_duplicate_or_add("  lumo   pro builds an independent foundation model. ") is True

    near = MinHashNearDeduplicator(jaccard_threshold=0.70, shingle_size=4)
    base = (
        "LUMO Pro is an independent PyTorch decoder transformer trained from random "
        "initialization with RMSNorm RoPE grouped query attention and SwiGLU layers."
    )
    slight_variant = (
        "LUMO Pro is an independent PyTorch decoder transformer trained from random "
        "initialization with RMSNorm RoPE grouped query attention and SwiGLU blocks."
    )
    distinct = "भारत में शिक्षा और विज्ञान के क्षेत्र में आधुनिक तकनीक का महत्व लगातार बढ़ रहा है।"

    assert near.is_near_duplicate_or_add(base) is False
    assert near.is_near_duplicate_or_add(slight_variant) is True
    assert near.is_near_duplicate_or_add(distinct) is False

    guard = ContaminationGuard(ngram_size=6)
    eval_sample = "Solve the quadratic equation x squared minus five x plus six equals zero."
    guard.register_eval_document(eval_sample)
    assert guard.is_contaminated("Question: " + eval_sample + " Answer: 2 and 3.") is True
    assert guard.is_contaminated("Completely unrelated Hindi lesson about photosynthesis.") is False


def test_end_to_end_prepare_and_model_forward(tmp_path: Path) -> None:
    # 1. Create approved multilingual + code raw corpus
    raw_file = tmp_path / "approved_corpus.jsonl"
    docs = [
        {"text": f"Lesson {i}: Transformers use causal self-attention and RoPE positional encoding to predict the next token accurately."}
        for i in range(18)
    ] + [
        {"text": f"पाठ {i}: भारत में हिंदी और विज्ञान की शिक्षा को सरल बनाने के लिए स्वतंत्र मॉडल तैयार किया जा रहा है।"}
        for i in range(12)
    ] + [
        {"text": f"Hinglish guide {i}: Bhai PyTorch mein real forward aur backward pass chalana zaroori hota hai."}
        for i in range(10)
    ] + [
        {"text": f"def compute_square_{i}(n: int) -> int:\n    return n * n + {i}\n"}
        for i in range(10)
    ]
    raw_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in docs) + "\n",
        encoding="utf-8",
    )

    # Held-out eval doc that MUST be blocked if present in training raw corpus
    eval_file = tmp_path / "held_out_eval.jsonl"
    leaked_text = "Held out benchmark secret sentence about quantum computing error correction codes."
    eval_file.write_text(json.dumps({"text": leaked_text}) + "\n", encoding="utf-8")
    with raw_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"text": leaked_text}) + "\n")

    # 2. Train tokenizer from scratch on the raw corpus
    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[raw_file],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(tokenizer_version="lumo-bpe-ds-test", vocab_size=512, min_frequency=2),
    )
    tokenizer = LumoTokenizer.load(tok_dir, verify_checksums=True)

    # 3. Prepare tokenized memmap shards deterministically
    spec = DatasetSourceSpec(
        source_name="test_multilingual_mix",
        origin="local://unit_test",
        license="MIT",
        permission_status="approved",
        language="multilingual",
        category="educational",
        collection_date="2026-12-21",
        file_path=str(raw_file),
    )
    prep_cfg = PreparationConfig(
        mixture=DatasetMixtureConfig(seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15),
        cleaning=CleaningConfig(min_chars=20),
        enable_near_dedup=False,  # Keep synthetic numbered lessons distinct for split size test
        contamination_ngram_size=6,
    )
    summary = prepare_tokenized_corpus(
        source_specs=[spec],
        tokenizer=tokenizer,
        processed_dir=tmp_path / "processed",
        tokenized_dir=tmp_path / "tokenized",
        config=prep_cfg,
        held_out_eval_paths=[eval_file],
    )
    assert summary.contaminated_blocked == 1
    assert summary.total_kept_documents == len(docs)
    assert summary.total_tokens > 200
    assert summary.dataset_manifest_path.is_file()
    assert summary.split_manifest_path.is_file()

    # 4. Stream batches from memory-mapped shards straight into LumoProForCausalLM
    train_loader, val_loader = create_pretraining_dataloaders(
        tokenized_dir=tmp_path / "tokenized",
        seq_len=32,
        batch_size=4,
        seed=42,
    )
    assert val_loader is not None
    batch = next(iter(train_loader))
    assert batch["input_ids"].shape[1] == 32
    assert "document_ids" in batch

    model_cfg = get_preset_config("tiny-cpu", vocab_size=tokenizer.vocab_size)
    model = LumoProForCausalLM(model_cfg)
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        document_ids=batch["document_ids"],
        labels=batch["labels"],
    )
    assert out.loss is not None and torch.isfinite(out.loss)
