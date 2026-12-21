"""Independent Byte-Level BPE tokenizer training pipeline for LUMO Pro."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)

from lumo_foundation.tokenizer.special_tokens import (
    CHAT_FORMAT_VERSION,
    DEFAULT_SPECIAL_TOKENS,
    LumoSpecialTokens,
)

# Unicode-aware pre-tokenization pattern:
# - Keeps Devanagari / Indic combining marks (\p{M}) attached to base letters (\p{L})
# - Splits numbers into 1-3 digit chunks for stronger arithmetic generalization
# - Preserves code punctuation, indentation, and newlines cleanly
LUMO_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@dataclass
class TokenizerTrainingConfig:
    """Versioned configuration for training a LUMO Pro Byte-Level BPE tokenizer."""

    tokenizer_version: str = "lumo-bpe-v1"
    vocab_size: int = 32768
    min_frequency: int = 2
    max_token_length: int = 32
    text_field: str = "text"
    normalization: str = "NFC"
    pretokenize_regex: str = LUMO_PRETOKENIZE_REGEX
    chat_format_version: str = CHAT_FORMAT_VERSION
    limit_alphabet: int = 1000
    batch_iterator_size: int = 1024
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        min_allowed = len(DEFAULT_SPECIAL_TOKENS.ordered_tokens()) + 256
        if self.vocab_size < min_allowed:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be at least {min_allowed} "
                f"(256 byte-level symbols + {len(DEFAULT_SPECIAL_TOKENS.ordered_tokens())} special tokens)."
            )
        if self.min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {self.min_frequency}.")
        if self.max_token_length < 4:
            raise ValueError(f"max_token_length must be >= 4, got {self.max_token_length}.")
        if self.normalization not in {"NFC", "NFKC", "NONE"}:
            raise ValueError(
                f"Unsupported normalization {self.normalization!r}; choose 'NFC', 'NFKC', or 'NONE'."
            )


@dataclass(frozen=True)
class TokenizerTrainingResult:
    """Verified summary of saved LUMO tokenizer artifacts."""

    output_dir: Path
    tokenizer_version: str
    actual_vocab_size: int
    configured_vocab_size: int
    total_records_seen: int
    total_characters_seen: int
    corpus_files_count: int
    master_sha256: str
    artifact_checksums: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(text: str, mode: str) -> str:
    if mode == "NFC":
        return unicodedata.normalize("NFC", text)
    if mode == "NFKC":
        return unicodedata.normalize("NFKC", text)
    return text


def _iter_texts_from_file(path: Path, text_field: str, normalization: str) -> Iterator[str]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="strict") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
                if not isinstance(record, dict) or text_field not in record:
                    continue
                val = record[text_field]
                if isinstance(val, str) and val.strip():
                    yield _normalize_text(val, normalization)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        for record in items:
            if isinstance(record, dict) and isinstance(record.get(text_field), str):
                val = record[text_field]
                if val.strip():
                    yield _normalize_text(val, normalization)
            elif isinstance(record, str) and record.strip():
                yield _normalize_text(record, normalization)
    elif suffix in {".txt", ".md", ".py", ".ts", ".js"}:
        with path.open("r", encoding="utf-8", errors="strict") as f:
            buffer: list[str] = []
            for line in f:
                if line.strip() == "":
                    if buffer:
                        yield _normalize_text("".join(buffer), normalization)
                        buffer = []
                else:
                    buffer.append(line)
            if buffer:
                yield _normalize_text("".join(buffer), normalization)
    else:
        raise ValueError(
            f"Unsupported corpus file extension {suffix!r} for {path}. "
            "Supported formats: .jsonl, .json, .txt, .md, .py, .ts, .js."
        )


def _build_normalizer(mode: str) -> normalizers.Normalizer | None:
    if mode == "NFC":
        return normalizers.NFC()
    if mode == "NFKC":
        return normalizers.NFKC()
    return None


def _extract_vocab_and_merges(tokenizer_json_path: Path) -> tuple[dict[str, int], list[str]]:
    raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    model_section = raw.get("model", {})
    vocab = model_section.get("vocab", {})
    if not isinstance(vocab, dict) or not vocab:
        raise RuntimeError("Trained tokenizer.json is missing a valid model.vocab mapping.")

    raw_merges = model_section.get("merges", [])
    merges: list[str] = []
    for entry in raw_merges:
        if isinstance(entry, str):
            merges.append(entry)
        elif isinstance(entry, list) and len(entry) == 2:
            merges.append(f"{entry[0]} {entry[1]}")
    return vocab, merges


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return path


def train_lumo_tokenizer(
    corpus_paths: list[str | Path],
    output_dir: str | Path,
    config: TokenizerTrainingConfig | None = None,
    special_tokens: LumoSpecialTokens = DEFAULT_SPECIAL_TOKENS,
) -> TokenizerTrainingResult:
    """Train a brand-new Byte-Level BPE tokenizer from approved local corpus files.

    Saves:
      - tokenizer.json
      - vocab.json
      - merges.txt
      - special_tokens.json
      - tokenizer_config.json
      - corpus_manifest.json
      - checksums.sha256.json
    """
    cfg = config or TokenizerTrainingConfig()
    cfg.validate()

    resolved_paths = [Path(p).resolve() for p in corpus_paths]
    if not resolved_paths:
        raise ValueError("At least one approved corpus file must be provided for tokenizer training.")
    for p in resolved_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Corpus file not found: {p}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build clean Byte-Level BPE tokenizer pipeline from scratch
    tokenizer = Tokenizer(models.BPE(unk_token=special_tokens.unk_token, byte_fallback=False))
    norm = _build_normalizer(cfg.normalization)
    if norm is not None:
        tokenizer.normalizer = norm

    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(cfg.pretokenize_regex),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    ordered_special = [
        AddedToken(
            tok,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=True,
        )
        for tok in special_tokens.ordered_tokens()
    ]

    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        min_frequency=cfg.min_frequency,
        max_token_length=cfg.max_token_length,
        special_tokens=ordered_special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        limit_alphabet=cfg.limit_alphabet,
        show_progress=False,
    )

    # 2. Stream corpus batches while computing verifiable corpus statistics
    total_records = 0
    total_chars = 0
    corpus_entries: list[dict[str, Any]] = []

    for p in resolved_paths:
        file_records = 0
        file_chars = 0
        for text in _iter_texts_from_file(p, cfg.text_field, cfg.normalization):
            file_records += 1
            file_chars += len(text)
        corpus_entries.append(
            {
                "path": str(p),
                "filename": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": compute_file_sha256(p),
                "record_count": file_records,
                "char_count": file_chars,
            }
        )
        total_records += file_records
        total_chars += file_chars

    if total_records == 0:
        raise ValueError("Provided corpus files contain zero non-empty text records.")

    def _batch_iterator() -> Iterator[list[str]]:
        batch: list[str] = []
        for p in resolved_paths:
            for text in _iter_texts_from_file(p, cfg.text_field, cfg.normalization):
                batch.append(text)
                if len(batch) >= cfg.batch_iterator_size:
                    yield batch
                    batch = []
        if batch:
            yield batch

    tokenizer.train_from_iterator(_batch_iterator(), trainer=trainer)

    # 3. Verify exact special token ID alignment (must match LumoProConfig)
    expected_ids = special_tokens.token_to_id_map()
    for tok, expected_id in expected_ids.items():
        actual_id = tokenizer.token_to_id(tok)
        if actual_id != expected_id:
            raise RuntimeError(
                f"Special token ID mismatch for {tok!r}: expected {expected_id}, got {actual_id}."
            )

    actual_vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)

    # 4. Save all required tokenizer artifacts atomically into output_dir
    tokenizer_json_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_json_path))

    vocab, merges = _extract_vocab_and_merges(tokenizer_json_path)
    sorted_vocab = dict(sorted(vocab.items(), key=lambda kv: kv[1]))

    vocab_path = _write_json(out_dir / "vocab.json", sorted_vocab)
    merges_path = out_dir / "merges.txt"
    merges_content = "#version: 0.2 - lumo-bpe\n" + "\n".join(merges) + "\n"
    merges_path.write_text(merges_content, encoding="utf-8")

    special_tokens_path = _write_json(out_dir / "special_tokens.json", special_tokens.to_dict())

    trained_at = datetime.now(timezone.utc).isoformat()
    corpus_manifest_payload = {
        "tokenizer_version": cfg.tokenizer_version,
        "created_at_utc": trained_at,
        "corpus_files_count": len(corpus_entries),
        "total_records": total_records,
        "total_characters": total_chars,
        "files": corpus_entries,
    }
    corpus_manifest_path = _write_json(out_dir / "corpus_manifest.json", corpus_manifest_payload)

    config_payload = {
        **asdict(cfg),
        "actual_vocab_size": actual_vocab_size,
        "trained_at_utc": trained_at,
        "model_family": "lumo-pro",
        "algorithm": "byte-level-bpe",
    }
    tokenizer_config_path = _write_json(out_dir / "tokenizer_config.json", config_payload)

    # 5. Compute per-file SHA-256 and deterministic master tokenizer SHA-256
    tracked_files = [
        tokenizer_json_path,
        vocab_path,
        merges_path,
        special_tokens_path,
        tokenizer_config_path,
        corpus_manifest_path,
    ]
    checksums = {f.name: compute_file_sha256(f) for f in tracked_files}
    master_hash_input = json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode("utf-8")
    master_sha256 = hashlib.sha256(master_hash_input).hexdigest()

    _write_json(
        out_dir / "checksums.sha256.json",
        {
            "tokenizer_version": cfg.tokenizer_version,
            "master_sha256": master_sha256,
            "files": checksums,
        },
    )

    return TokenizerTrainingResult(
        output_dir=out_dir,
        tokenizer_version=cfg.tokenizer_version,
        actual_vocab_size=actual_vocab_size,
        configured_vocab_size=cfg.vocab_size,
        total_records_seen=total_records,
        total_characters_seen=total_chars,
        corpus_files_count=len(corpus_entries),
        master_sha256=master_sha256,
        artifact_checksums=checksums,
    )
