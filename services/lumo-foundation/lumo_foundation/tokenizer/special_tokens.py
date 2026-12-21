"""Canonical special tokens and versioned chat serialization (lumo-chat-v1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

CHAT_FORMAT_VERSION = "lumo-chat-v1"

ChatRole = Literal["system", "user", "assistant", "tool_call", "tool_result"]


@dataclass(frozen=True)
class LumoSpecialTokens:
    """Exact special tokens required across pretraining, SFT, tool use, and inference.

    ID assignment is locked to the ordered tuple returned by `ordered_tokens()` so
    `pad_token_id=0`, `bos_token_id=1`, and `eos_token_id=2` always match LumoProConfig.
    """

    pad_token: str = "<|pad|>"
    bos_token: str = "<|bos|>"
    eos_token: str = "<|eos|>"
    unk_token: str = "<|unk|>"
    system_token: str = "<|system|>"
    user_token: str = "<|user|>"
    assistant_token: str = "<|assistant|>"
    tool_call_token: str = "<|tool_call|>"
    tool_result_token: str = "<|tool_result|>"
    eot_token: str = "<|eot|>"
    doc_sep_token: str = "<|doc_sep|>"

    def ordered_tokens(self) -> tuple[str, ...]:
        return (
            self.pad_token,          # 0
            self.bos_token,          # 1
            self.eos_token,          # 2
            self.unk_token,          # 3
            self.system_token,       # 4
            self.user_token,         # 5
            self.assistant_token,    # 6
            self.tool_call_token,    # 7
            self.tool_result_token,  # 8
            self.eot_token,          # 9
            self.doc_sep_token,      # 10
        )

    def token_to_id_map(self) -> dict[str, int]:
        return {tok: idx for idx, tok in enumerate(self.ordered_tokens())}

    def role_token(self, role: ChatRole) -> str:
        mapping: dict[ChatRole, str] = {
            "system": self.system_token,
            "user": self.user_token,
            "assistant": self.assistant_token,
            "tool_call": self.tool_call_token,
            "tool_result": self.tool_result_token,
        }
        if role not in mapping:
            raise ValueError(f"Unsupported chat role {role!r}. Expected one of {list(mapping)}.")
        return mapping[role]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chat_format_version": CHAT_FORMAT_VERSION,
            "tokens": asdict(self),
            "ordered_tokens": list(self.ordered_tokens()),
            "token_ids": self.token_to_id_map(),
        }


DEFAULT_SPECIAL_TOKENS = LumoSpecialTokens()
SPECIAL_TOKENS_ORDERED: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS.ordered_tokens()
SPECIAL_TOKEN_IDS: dict[str, int] = DEFAULT_SPECIAL_TOKENS.token_to_id_map()


@dataclass(frozen=True)
class ChatMessage:
    """Validated chat message record for LUMO chat serialization."""

    role: ChatRole
    content: str

    def __post_init__(self) -> None:
        DEFAULT_SPECIAL_TOKENS.role_token(self.role)
        if not isinstance(self.content, str):
            raise TypeError(f"ChatMessage.content must be str, got {type(self.content).__name__}.")


def format_chat_turn(
    message: ChatMessage,
    special_tokens: LumoSpecialTokens = DEFAULT_SPECIAL_TOKENS,
) -> str:
    """Serialize a single conversation turn in `lumo-chat-v1` format."""
    role_tok = special_tokens.role_token(message.role)
    return f"{role_tok}\n{message.content}{special_tokens.eot_token}\n"


def format_chat_prompt(
    messages: list[ChatMessage] | list[dict[str, str]],
    add_generation_prompt: bool = True,
    add_bos: bool = True,
    add_eos: bool = False,
    special_tokens: LumoSpecialTokens = DEFAULT_SPECIAL_TOKENS,
) -> str:
    """Serialize a full multi-turn conversation in `lumo-chat-v1` format.

    Args:
        messages: Sequence of ChatMessage instances or {"role": ..., "content": ...} dicts.
        add_generation_prompt: Append `<|assistant|>\\n` at the end for inference prompting.
        add_bos: Prepend `<|bos|>`.
        add_eos: Append `<|eos|>` (typically True for SFT training examples, False for inference).
    """
    if add_generation_prompt and add_eos:
        raise ValueError("add_generation_prompt and add_eos cannot both be True simultaneously.")

    normalized: list[ChatMessage] = []
    for item in messages:
        if isinstance(item, ChatMessage):
            normalized.append(item)
        elif isinstance(item, dict) and "role" in item and "content" in item:
            normalized.append(ChatMessage(role=item["role"], content=item["content"]))  # type: ignore[arg-type]
        else:
            raise ValueError(f"Invalid message record: {item!r}")

    parts: list[str] = []
    if add_bos:
        parts.append(special_tokens.bos_token)

    for msg in normalized:
        parts.append(format_chat_turn(msg, special_tokens=special_tokens))

    if add_generation_prompt:
        parts.append(f"{special_tokens.assistant_token}\n")
    elif add_eos:
        parts.append(special_tokens.eos_token)

    return "".join(parts)
