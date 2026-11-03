from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass, field
from typing import Dict, Tuple

try:  # dual-import-guard
    from .pii_detector import PIIDetectorEngine
except ImportError:
    from pii_detector import PIIDetectorEngine


@dataclass
class EphemeralPrivacyVault:
    vault_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    token_to_raw: Dict[str, str] = field(default_factory=dict)
    raw_to_token: Dict[str, str] = field(default_factory=dict)


class DifferentialPrivacyAndVaultFilter:
    """
    Provides reversible request-scoped PII vault tokenization and
    epsilon-Differential Privacy Laplace noise mechanisms.
    """

    def __init__(self, pii_detector: PIIDetectorEngine | None = None) -> None:
        self.pii_detector = pii_detector or PIIDetectorEngine()
        self._vaults: Dict[str, EphemeralPrivacyVault] = {}

    def pseudonimize_with_vault(self, text: str) -> Tuple[str, str]:
        """Replaces PII with numbered placeholders (<|VAULT_INDIA_PAN_1|>) and returns (safe_text, vault_id)."""
        vault = EphemeralPrivacyVault()
        scan = self.pii_detector.scan_and_redact(text)
        if not scan.contains_pii:
            self._vaults[vault.vault_id] = vault
            return text, vault.vault_id

        safe_text = text
        for idx, ent in enumerate(reversed(scan.entities), start=1):
            if ent.raw_value in vault.raw_to_token:
                placeholder = vault.raw_to_token[ent.raw_value]
            else:
                placeholder = f"<|VAULT_{ent.pii_type}_{idx}|>"
                vault.token_to_raw[placeholder] = ent.raw_value
                vault.raw_to_token[ent.raw_value] = placeholder

            s, e = ent.span
            safe_text = safe_text[:s] + placeholder + safe_text[e:]

        self._vaults[vault.vault_id] = vault
        return safe_text, vault.vault_id

    def restore_from_vault(self, llm_output: str, vault_id: str, authorized: bool = True) -> str:
        if not authorized or vault_id not in self._vaults:
            return llm_output
        vault = self._vaults[vault_id]
        restored = llm_output
        for token_tag, raw_val in vault.token_to_raw.items():
            restored = restored.replace(token_tag, raw_val)
        return restored

    def destroy_vault(self, vault_id: str) -> None:
        self._vaults.pop(vault_id, None)

    @staticmethod
    def apply_laplace_differential_privacy(
        true_numeric_value: float,
        sensitivity_l1: float = 1.0,
        epsilon: float = 1.0,
        seed: int | None = None,
    ) -> float:
        """Adds calibrated Laplace(0, b = sensitivity / epsilon) noise to protect individual records."""
        if epsilon <= 0:
            raise ValueError("Differential privacy epsilon must be positive.")
        rng = random.Random(seed)
        scale_b = sensitivity_l1 / float(epsilon)
        u = rng.uniform(-0.4999, 0.4999)
        sign = 1.0 if u >= 0 else -1.0
        laplace_noise = -scale_b * sign * math.log(1.0 - 2.0 * abs(u))
        return round(true_numeric_value + laplace_noise, 4)
