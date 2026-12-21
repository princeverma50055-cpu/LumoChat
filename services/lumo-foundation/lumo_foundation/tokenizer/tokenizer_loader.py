"""Verified LUMO Pro tokenizer loader, chat encoder, and SFT label masker."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from lumo_foundation.model.config import LumoProConfig
from lumo_foundation.tokenizer.special_tokens import (
    CHAT_FORMAT_VERSION,
    DEFAULT_SPECIAL_TOKENS,
    ChatMessage,
    LumoSpecialTokens,
    format_chat_prompt,
    format_chat_turn,
)
from lumo_foundation.tokenizer.train_tokenizer import compute_file_sha256


class TokenizerIntegrityError(RuntimeError):
    """Raised when tokenizer files are missing, corrupted, or fail SHA-256 checks."""


@dataclass(frozen=True)
class EncodedChatExample:
    """Tokenized SFT chat sequence with assistant-only loss masking (-100)."""

    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    assistant_token_count: int


REQUIRED_ARTIFACT_FILES = (
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens.json",
    "tokenizer_config.json",
    "corpus_manifest.json",
    "checksums.sha256.json",
)


def verify_tokenizer_artifacts(tokenizer_dir: str | Path) -> dict[str, Any]:
    """Verify presence and SHA-256 integrity of every LUMO tokenizer artifact."""
    root = Path(tokenizer_dir).resolve()
    if not root.is_dir():
        raise TokenizerIntegrityError(f"Tokenizer directory does not exist: {root}")

    for filename in REQUIRED_ARTIFACT_FILES:
        if not (root / filename).is_file():
            raise TokenizerIntegrityError(f"Missing required tokenizer artifact: {root / filename}")

    try:
        checksum_doc = json.loads((root / "checksums.sha256.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TokenizerIntegrityError(f"Failed to read checksums.sha256.json: {exc}") from exc

    expected_files = checksum_doc.get("files")
    expected_master = checksum_doc.get("master_sha256")
    if not isinstance(expected_files, dict) or not isinstance(expected_master, str):
        raise TokenizerIntegrityError("checksums.sha256.json has invalid structure.")

    verified_hashes: dict[str, str] = {}
    for filename, expected_hash in expected_files.items():
        target = root / filename
        if not target.is_file():
            raise TokenizerIntegrityError(f"Tracked artifact missing: {target}")
        actual_hash = compute_file_sha256(target)
        if actual_hash != expected_hash:
            raise TokenizerIntegrityError(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}."
            )
        verified_hashes[filename] = actual_hash

    recomputed_master = hashlib.sha256(
        json.dumps(verified_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed_master != expected_master:
        raise TokenizerIntegrityError(
            f"Master tokenizer SHA-256 mismatch: expected {expected_master}, got {recomputed_master}."
        )

    return {
        "verified": True,
        "tokenizer_dir": str(root),
        "tokenizer_version": checksum_doc.get("tokenizer_version"),
        "master_sha256": recomputed_master,
        "verified_files": len(verified_hashes),
    }


class LumoTokenizer:
    """First-party runtime wrapper around a trained LUMO Pro Byte-Level BPE tokenizer."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        tokenizer_dir: Path,
        config_data: dict[str, Any],
        special_tokens: LumoSpecialTokens,
        master_sha256: str,
    ) -> None:
        self._tokenizer = tokenizer
        self.tokenizer_dir = tokenizer_dir
        self.config_data = config_data
        self.special_tokens = special_tokens
        self.master_sha256 = master_sha256

        self.pad_token_id = self._require_token_id(special_tokens.pad_token)
        self.bos_token_id = self._require_token_id(special_tokens.bos_token)
        self.eos_token_id = self._require_token_id(special_tokens.eos_token)
        self.unk_token_id = self._require_token_id(special_tokens.unk_token)
        self.eot_token_id = self._require_token_id(special_tokens.eot_token)
        self.doc_sep_token_id = self._require_token_id(special_tokens.doc_sep_token)

    def _require_token_id(self, token: str) -> int:
        tid = self._tokenizer.token_to_id(token)
        if tid is None:
            raise TokenizerIntegrityError(f"Required special token {token!r} missing from vocabulary.")
        return int(tid)

    @classmethod
    def load(
        cls,
        tokenizer_dir: str | Path,
        verify_checksums: bool = True,
    ) -> LumoTokenizer:
        """Load a LUMO tokenizer directory with integrity validation."""
        root = Path(tokenizer_dir).resolve()
        master_sha256 = ""
        if verify_checksums:
            verification = verify_tokenizer_artifacts(root)
            master_sha256 = str(verification["master_sha256"])
        else:
            checksum_path = root / "checksums.sha256.json"
            if checksum_path.is_file():
                master_sha256 = str(
                    json.loads(checksum_path.read_text(encoding="utf-8")).get("master_sha256", "")
                )

        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        config_data = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        special_doc = json.loads((root / "special_tokens.json").read_text(encoding="utf-8"))
        tokens_dict = special_doc.get("tokens", {})
        special_tokens = LumoSpecialTokens(**tokens_dict) if tokens_dict else DEFAULT_SPECIAL_TOKENS

        return cls(
            tokenizer=tokenizer,
            tokenizer_dir=root,
            config_data=config_data,
            special_tokens=special_tokens,
            master_sha256=master_sha256,
        )

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size(with_added_tokens=True))

    @property
    def tokenizer_version(self) -> str:
        return str(self.config_data.get("tokenizer_version", "unknown"))

    @property
    def chat_format_version(self) -> str:
        return str(self.config_data.get("chat_format_version", CHAT_FORMAT_VERSION))

    def validate_model_compatibility(self, model_config: LumoProConfig) -> None:
        """Enforce exact vocabulary and special token alignment with LumoProConfig."""
        if model_config.vocab_size != self.vocab_size:
            raise ValueError(
                f"Vocabulary size mismatch: model_config.vocab_size={model_config.vocab_size} "
                f"!= tokenizer.vocab_size={self.vocab_size}. "
                "Model vocabulary size must exactly match the trained tokenizer."
            )
        for name, m_id, t_id in (
            ("pad_token_id", model_config.pad_token_id, self.pad_token_id),
            ("bos_token_id", model_config.bos_token_id, self.bos_token_id),
            ("eos_token_id", model_config.eos_token_id, self.eos_token_id),
        ):
            if m_id != t_id:
                raise ValueError(
                    f"Special token ID mismatch for {name}: model_config has {m_id}, "
                    f"tokenizer has {t_id}."
                )

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"encode() expects str, got {type(text).__name__}")
        ids: list[int] = list(self._tokenizer.encode(text, add_special_tokens=True).ids)
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
        return ids

    def encode_batch(
        self,
        texts: list[str],
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
    ) -> list[list[int]]:
        encoded = self._tokenizer.encode_batch(texts, add_special_tokens=True)
        out: list[list[int]] = []
        for item in encoded:
            ids = list(item.ids)
            if add_bos:
                ids = [self.bos_token_id] + ids
            if add_eos:
                ids = ids + [self.eos_token_id]
            if max_length is not None and len(ids) > max_length:
                ids = ids[:max_length]
            out.append(ids)
        return out

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        if not token_ids:
            return ""
        return str(self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens))

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._tokenizer.id_to_token(token_id)

    def format_chat(
        self,
        messages: list[ChatMessage] | list[dict[str, str]],
        add_generation_prompt: bool = True,
        add_bos: bool = True,
        add_eos: bool = False,
    ) -> str:
        return format_chat_prompt(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            add_bos=add_bos,
            add_eos=add_eos,
            special_tokens=self.special_tokens,
        )

    def encode_chat_for_sft(
        self,
        messages: list[ChatMessage] | list[dict[str, str]],
        max_length: int | None = None,
        train_on_tool_calls: bool = True,
    ) -> EncodedChatExample:
        """Encode a multi-turn conversation with exact assistant-only loss masking.

        Non-assistant tokens (system, user, tool_result, role headers) receive label `-100`.
        Assistant response tokens (and optional tool_call payloads + their `<|eot|>`) are trained.
        """
        normalized: list[ChatMessage] = [
            m if isinstance(m, ChatMessage) else ChatMessage(role=m["role"], content=m["content"])  # type: ignore[arg-type]
            for m in messages
        ]

        input_ids: list[int] = [self.bos_token_id]
        labels: list[int] = [-100]
        assistant_tokens = 0

        trainable_roles = {"assistant", "tool_call"} if train_on_tool_calls else {"assistant"}

        for msg in normalized:
            role_header = f"{self.special_tokens.role_token(msg.role)}\n"
            header_ids = self.encode(role_header, add_bos=False, add_eos=False)
            body_and_eot = f"{msg.content}{self.special_tokens.eot_token}\n"
            body_ids = self.encode(body_and_eot, add_bos=False, add_eos=False)

            input_ids.extend(header_ids)
            labels.extend([-100] * len(header_ids))

            input_ids.extend(body_ids)
            if msg.role in trainable_roles:
                labels.extend(body_ids)
                assistant_tokens += len(body_ids)
            else:
                labels.extend([-100] * len(body_ids))

        input_ids.append(self.eos_token_id)
        labels.append(self.eos_token_id if assistant_tokens > 0 else -100)

        if max_length is not None and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]
            assistant_tokens = sum(1 for x in labels if x != -100)

        return EncodedChatExample(
            input_ids=input_ids,
            labels=labels,
            attention_mask=[1] * len(input_ids),
            assistant_token_count=assistant_tokens,
        )

    def pack_documents(
        self,
        documents: list[str],
        max_length: int,
    ) -> tuple[list[int], list[int]]:
        """Pack multiple documents into one sequence separated by `<|doc_sep|>` with `document_ids`."""
        if max_length < 2:
            raise ValueError(f"max_length must be >= 2, got {max_length}")

        token_ids: list[int] = []
        document_ids: list[int] = []

        for doc_idx, text in enumerate(documents):
            encoded = self.encode(text, add_bos=True, add_eos=True)
            if doc_idx > 0:
                encoded = [self.doc_sep_token_id] + encoded
            remaining = max_length - len(token_ids)
            if remaining <= 0:
                break
            chunk = encoded[:remaining]
            token_ids.extend(chunk)
            document_ids.extend([doc_idx] * len(chunk))

        return token_ids, document_ids

    def get_metadata(self) -> dict[str, Any]:
        return {
            "tokenizer_version": self.tokenizer_version,
            "chat_format_version": self.chat_format_version,
            "vocab_size": self.vocab_size,
            "master_sha256": self.master_sha256,
            "special_token_ids": self.special_tokens.token_to_id_map(),
            "tokenizer_dir": str(self.tokenizer_dir),
        }
