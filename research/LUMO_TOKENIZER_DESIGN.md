# LUMO Byte-Level BPE Tokenizer Specification

**Reference Implementation:** `services/ai-research/training/tokenizer_trainer.py`

## 1. Design Objectives
- **Zero Out-of-Vocabulary (`0.0% UNK`)**: Base vocabulary initialized with all 256 raw UTF-8 bytes (`<0x00>` .. `<0xFF>`), guaranteeing lossless encoding of arbitrary source code, mathematical symbols, and Indic scripts (Devanagari, Tamil, Bengali).
- **Digit & Whitespace Preservation**: Pre-tokenization regex splits numbers into 1–3 digit groups to improve arithmetic generalization and preserves indentation runs for Python/TypeScript code synthesis.

## 2. Reserved Control & Agentic Special Tokens
| Token ID | Special Token | Purpose |
|---|---|---|
| `0` | `<\|pad\|>` | Sequence padding token (masked with `-100` in loss) |
| `1` | `<\|begin_of_text\|>` | Document / sequence BOS boundary |
| `2` | `<\|end_of_text\|>` | Document / sequence EOS boundary |
| `3..4` | `<\|im_start\|>`, `<\|im_end\|>` | ChatML multi-turn role framing |
| `8` | `<\|thought\|>` | System-2 internal reasoning trace delimiter |
| `9..10` | `<\|tool_call\|>`, `<\|tool_result\|>` | Autonomous ReAct agent tool invocation markers |
| `11..13` | `<\|fim_prefix\|>`, `<\|fim_middle\|>`, `<\|fim_suffix\|>` | Fill-in-the-Middle (FIM) code completion |
