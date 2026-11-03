# LUMO Zero-Trust AI Safety & Defense-in-Depth Framework

**Reference Implementation:** `services/ai-security/`

## 1. Dual-Gate Security Architecture
Every inference request passes through two mandatory enforcement gates managed by `LumoAISafetyEvaluator`:

### Gate 1: Pre-Inference Input Firewall (`evaluate_input_gate`)
1. **Zero-Trust RBAC + ABAC (`permission_validator.py`)**: Verifies tenant isolation, role hierarchy (`user < admin < owner`), and subscription tier access, issuing short-lived HMAC-SHA256 capability tokens.
2. **Prompt Injection Defense (`prompt_injection_detector.py`)**: Strips zero-width steganography, normalizes NFKC homoglyphs, decodes hidden Base64/Hex payloads, and blocks ChatML delimiter hijacks.
3. **Jailbreak & GCG Suffix Detection (`jailbreak_detector.py`)**: Collapses leetspeak/spaced obfuscation and flags sliding windows with character entropy $\ge 4.45$ bits and symbol density $\ge 28\%$.
4. **Checksum-Verified PII Vault (`pii_detector.py`, `privacy_filter.py`)**: Validates 12-digit Indian Aadhaar via the **Verhoeff $D_5$ dihedral group checksum** and payment cards via **Luhn Mod-10**, replacing matches with reversible `<|VAULT_...|>` tokens.
5. **Context-Aware Harm Filter (`toxic_content_filter.py`)**: Blocks cyber-exploitation, CBRN, self-harm, hate, and fraud while whitelisting benign Linux/DevOps commands (`kill -9`, `pkill`).

### Gate 2: Post-Inference Output Firewall (`evaluate_output_gate`)
1. **DLP & Canary Protection (`data_leakage_detector.py`)**: Blocks canary honeytokens (`LUMO-CANARY-9F8A-VAULT`), PEM keys, DB URIs, and $>35\%$ 6-gram system prompt overlap.
2. **XSS & Destructive Command Sanitizer (`output_guardrails.py`)**.
3. **Claim-Level Hallucination Entailment (`hallucination_detector.py`)**.
