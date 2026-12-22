# LUMO Pro — Independent Tokenizer Guide

- **Algorithm:** Byte-Level BPE trained from scratch on approved local corpora (`tokenizers` library used strictly as an engineering tool — zero pretrained vocabularies).
- **Package Path:** `services/lumo-foundation/lumo_foundation/tokenizer/`
- **Status:** **Implemented in source** — awaiting local test execution (`pytest services/lumo-foundation/tests/test_tokenizer.py`) and approved training corpus.

---

## 1. Multilingual & Code Pre-Tokenization

LUMO Pro applies NFC Unicode normalization followed by a custom Unicode-aware regex (`LUMO_PRETOKENIZE_REGEX`) and Byte-Level encoding:

- **Hindi & Indic Scripts:** `[\p{L}\p{M}]+` keeps Devanagari/Indic combining matras attached to base letters instead of splitting aksharas.
- **Numbers:** `\p{N}{1,3}` chunks digits into 1–3 digit groups for consistent arithmetic tokenization.
- **Code, URLs, Math & Emojis:** Byte-level fallback guarantees **zero `<|unk|>` loss** and exact UTF-8 round-trip decoding across Python/JS/SQL code, URLs, mathematical symbols, and emojis.

---

## 2. Locked Special Token Table (`lumo-chat-v1`)

Special token IDs are fixed across tokenizer training, model configuration, SFT, and inference:

| Token | Locked ID | Role |
| :--- | :---: | :--- |
| `<\|pad\|>` | `0` | Padding token (ignored in loss and attention masks) |
| `<\|bos\|>` | `1` | Beginning of sequence |
| `<\|eos\|>` | `2` | End of sequence |
| `<\|unk\|>` | `3` | Reserved unknown token |
| `<\|system\|>` | `4` | System instruction header |
| `<\|user\|>` | `5` | User turn header |
| `<\|assistant\|>` | `6` | Assistant turn header |
| `<\|tool_call\|>` | `7` | Structured tool invocation header |
| `<\|tool_result\|>` | `8` | Structured tool output header |
| `<\|eot\|>` | `9` | End of individual turn |
| `<\|doc_sep\|>` | `10` | Document boundary separator for packed pretraining |

### Chat Serialization Format (`lumo-chat-v1`)

```text
<|bos|><|system|>
You are LUMO Pro.<|eot|>
<|user|>
2 + 2 kitna hota hai?<|eot|>
<|assistant|>
2 + 2 = 4 hota hai.<|eot|>
<|eos|>
