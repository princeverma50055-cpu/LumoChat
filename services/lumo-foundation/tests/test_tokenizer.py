"""Comprehensive tests for LUMO Pro's independent Byte-Level BPE tokenizer."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from lumo_foundation.model import LumoProConfig, get_preset_config
from lumo_foundation.tokenizer import (
    SPECIAL_TOKEN_IDS,
    SPECIAL_TOKENS_ORDERED,
    ChatMessage,
    LumoTokenizer,
    TokenizerIntegrityError,
    TokenizerTrainingConfig,
    train_lumo_tokenizer,
    verify_tokenizer_artifacts,
)


@pytest.fixture()
def trained_tokenizer_dir(tmp_path: Path) -> Path:
    corpus_file = tmp_path / "multilingual_corpus.jsonl"
    samples = [
        {"text": "LUMO Pro is an independent foundation model engineered by ProjectX Hub."},
        {"text": "भारत में हिंदी और अंग्रेजी दोनों का व्यापक उपयोग होता है। कृत्रिम बुद्धिमत्ता शिक्षा को बदल रही है।"},
        {"text": "Bhai aaj hum LUMO Pro ka khud ka neural network aur Byte-Level BPE tokenizer train kar rahe hain!"},
        {"text": "def rms_norm(x, eps=1e-6):\n    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()\n"},
        {"text": "Visit https://projectxhub.in/docs?v=1&lang=hi-IN for API specs and math: ∑(x_i^2) = π * r^2 <= ∞."},
        {"text": "Numbers & currency: ₹499.50, $1,250.00, 2026-12-21, 98.765%, 3.1415926535."},
        {"text": "Tamil வணக்கம், Bengali নমস্কার, Gujarati નમસ્તે, Marathi नमस्कार, Emoji 🚀🧠✨."},
        {"text": "SELECT id, title FROM conversations WHERE user_id = $1 ORDER BY updated_at DESC LIMIT 20;"},
    ] * 12  # Repeat so BPE learns meaningful merges across all scripts & code

    corpus_file.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in samples) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "tokenizer_v1"
    cfg = TokenizerTrainingConfig(
        tokenizer_version="lumo-bpe-test-v1",
        vocab_size=600,
        min_frequency=2,
    )
    result = train_lumo_tokenizer(
        corpus_paths=[corpus_file],
        output_dir=out_dir,
        config=cfg,
    )
    assert result.total_records_seen == len(samples)
    assert result.actual_vocab_size <= 600
    assert result.actual_vocab_size >= 256 + len(SPECIAL_TOKENS_ORDERED)
    return out_dir


def test_special_token_ids_match_model_config(trained_tokenizer_dir: Path) -> None:
    tok = LumoTokenizer.load(trained_tokenizer_dir, verify_checksums=True)
    for token_str, expected_id in SPECIAL_TOKEN_IDS.items():
        assert tok.token_to_id(token_str) == expected_id

    # Exact compatibility with LumoProConfig matching tokenizer.vocab_size
    cfg_ok = get_preset_config("tiny-cpu", vocab_size=tok.vocab_size)
    tok.validate_model_compatibility(cfg_ok)

    # Mismatched vocab size MUST fail loudly
    cfg_bad = LumoProConfig(vocab_size=tok.vocab_size + 128, hidden_size=128, intermediate_size=384, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    with pytest.raises(ValueError, match="Vocabulary size mismatch"):
        tok.validate_model_compatibility(cfg_bad)


@pytest.mark.parametrize(
    "sample_text",
    [
        "LUMO Pro trains every weight tensor from random initialization.",
        "नमस्ते! यह लूमो प्रो का अपना हिंदी टोकनाइज़र है — मात्राएँ और संयुक्ताक्षर सही रहने चाहिए।",
        "Hinglish test: Kal subah 9 baje IST par Bright Future Academy ka test set ready karna hai!",
        "class Attention(nn.Module):\n    def forward(self, x: Tensor) -> Tensor:\n        return x[:, :-1]\n",
        "URL & Math: https://projectxhub.in/lumo?model=lumo-pro&step=100 | ∀x ∈ ℝ, x² ≥ 0, ∑_{i=1}^n i = n(n+1)/2",
        "Unseen Unicode & Emojis: नमस्ते 🌍🔥🧪 日本語 한국어 العربية ©®™ — “quotes”",
    ],
)
def test_multilingual_and_code_round_trips(trained_tokenizer_dir: Path, sample_text: str) -> None:
    tok = LumoTokenizer.load(trained_tokenizer_dir, verify_checksums=True)
    ids = tok.encode(sample_text)
    assert len(ids) > 0
    assert tok.unk_token_id not in ids  # Byte-level BPE must never drop characters to UNK
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert decoded == unicodedata.normalize("NFC", sample_text)


def test_empty_and_very_long_inputs(trained_tokenizer_dir: Path) -> None:
    tok = LumoTokenizer.load(trained_tokenizer_dir, verify_checksums=True)

    # Empty string
    assert tok.encode("") == []
    assert tok.decode([]) == ""

    # Very long input (20,000+ chars across Hindi + English + Code)
    long_text = ("LUMO Pro हिंदी code: def f(x): return x + 1\n") * 500
    long_ids = tok.encode(long_text)
    assert len(long_ids) > 1000
    assert tok.decode(long_ids) == unicodedata.normalize("NFC", long_text)

    # max_length truncation
    truncated = tok.encode(long_text, add_bos=True, add_eos=True, max_length=64)
    assert len(truncated) == 64
    assert truncated[0] == tok.bos_token_id


def test_chat_serialization_and_sft_masking(trained_tokenizer_dir: Path) -> None:
    tok = LumoTokenizer.load(trained_tokenizer_dir, verify_checksums=True)
    messages = [
        ChatMessage(role="system", content="You are LUMO Pro."),
        ChatMessage(role="user", content="2 + 2 kitna hota hai?"),
        ChatMessage(role="assistant", content="2 + 2 = 4 hota hai."),
    ]

    prompt = tok.format_chat(messages[:2], add_generation_prompt=True)
    assert prompt.startswith("<|bos|><|system|>\n")
    assert prompt.endswith("<|assistant|>\n")

    sft_ex = tok.encode_chat_for_sft(messages)
    assert len(sft_ex.input_ids) == len(sft_ex.labels) == len(sft_ex.attention_mask)
    assert sft_ex.input_ids[0] == tok.bos_token_id
    assert sft_ex.labels[0] == -100
    assert sft_ex.input_ids[-1] == tok.eos_token_id
    assert sft_ex.labels[-1] == tok.eos_token_id
    assert sft_ex.assistant_token_count > 0

    # Decoded trainable tokens must correspond strictly to assistant reply (+ eot/eos)
    trainable_ids = [tid for tid in sft_ex.labels if tid != -100]
    trainable_text = tok.decode(trainable_ids, skip_special_tokens=True).strip()
    assert trainable_text == "2 + 2 = 4 hota hai."


def test_document_packing_and_tamper_detection(trained_tokenizer_dir: Path) -> None:
    tok = LumoTokenizer.load(trained_tokenizer_dir, verify_checksums=True)
    token_ids, doc_ids = tok.pack_documents(
        ["First document in English.", "दूसरा दस्तावेज़ हिंदी में।"],
        max_length=128,
    )
    assert len(token_ids) == len(doc_ids)
    assert tok.doc_sep_token_id in token_ids
    assert set(doc_ids) == {0, 1}

    # Tampering with tokenizer.json MUST fail SHA-256 verification
    target = trained_tokenizer_dir / "tokenizer.json"
    original = target.read_text(encoding="utf-8")
    target.write_text(original + " ", encoding="utf-8")

    with pytest.raises(TokenizerIntegrityError, match="SHA-256 mismatch"):
        verify_tokenizer_artifacts(trained_tokenizer_dir)

    with pytest.raises(TokenizerIntegrityError, match="SHA-256 mismatch"):
        LumoTokenizer.load(trained_tokenizer_dir, verify_checksums=True)
l
