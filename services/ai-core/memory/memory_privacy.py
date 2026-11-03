from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple


class PrivacySensitivityLevel(str):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED_PII = "restricted_pii"


@dataclass
class PrivacyAuditRecord:
    audit_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    user_id: str = ""
    operation: str = ""
    redacted_categories: List[str] = field(default_factory=list)
    sensitivity_level: str = PrivacySensitivityLevel.INTERNAL
    timestamp: float = field(default_factory=time.time)


@dataclass
class SanitizedMemoryPayload:
    clean_text: str
    sensitivity_level: str
    redacted_categories: List[str]
    contains_redactions: bool
    content_fingerprint: str


class MemoryPrivacyGuard:
    """
    Privacy firewall for LUMO Memory.
    Scrubs secrets and selected PII before memory persistence or embedding.
    """

    REDACTION_RULES: List[Tuple[str, re.Pattern[str], str]] = [
        (
            "lumo_or_openai_api_key",
            re.compile(
                r"\b(?:lumo_sk_[a-fA-F0-9]{16,64}|sk-[a-zA-Z0-9]{20,64})\b"
            ),
            "[REDACTED_API_KEY]",
        ),
        (
            "jwt_bearer_token",
            re.compile(
                r"\beyJ[a-zA-Z0-9_-]{10,}\.eyJ[a-zA-Z0-9_-]{10,}\."
                r"[a-zA-Z0-9_-]{10,}\b"
            ),
            "[REDACTED_JWT_TOKEN]",
        ),
        (
            "razorpay_secret",
            re.compile(r"\b(?:rzp_(?:live|test)_[a-zA-Z0-9]{8,32})\b"),
            "[REDACTED_RAZORPAY_KEY]",
        ),
        (
            "password_assignment",
            re.compile(
                r"""(?i)(password|passwd|secret_key|api_secret|pwd)\s*[:=]\s*['"]?([^\s'";,]{4,64})['"]?"""
            ),
            r"\1=[REDACTED_SECRET]",
        ),
        (
            "payment_card_number",
            re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
            "[REDACTED_CARD_NUMBER]",
        ),
        (
            "india_pan_number",
            re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b"),
            "[REDACTED_PAN_ID]",
        ),
        (
            "india_aadhaar_number",
            re.compile(r"\b[2-9]{1}[0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b"),
            "[REDACTED_AADHAAR_ID]",
        ),
    ]

    EMAIL_PATTERN = re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b"
    )
    PHONE_PATTERN = re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b")

    def __init__(
        self,
        hmac_secret: Optional[str] = None,
        mask_emails_and_phones: bool = False,
    ) -> None:
        self.hmac_secret = (
            hmac_secret
            or os.getenv(
                "LUMO_PRIVACY_HMAC_SECRET",
                "lumo-privacy-vault-key-2026",
            )
        ).encode("utf-8")
        self.mask_emails_and_phones = mask_emails_and_phones
        self.audit_trail: List[PrivacyAuditRecord] = []
        self._erased_users: Set[Tuple[str, str]] = set()

    def sanitize_for_storage(
        self,
        raw_text: str,
        tenant_id: str,
        user_id: str,
        mask_contact_info: Optional[bool] = None,
    ) -> SanitizedMemoryPayload:
        self.assert_tenant_user_scope(tenant_id, user_id)

        cleaned = raw_text
        triggered_categories: List[str] = []

        for category, pattern, replacement in self.REDACTION_RULES:
            if pattern.search(cleaned):
                cleaned = pattern.sub(replacement, cleaned)
                triggered_categories.append(category)

        should_mask_contact = (
            mask_contact_info
            if mask_contact_info is not None
            else self.mask_emails_and_phones
        )

        if should_mask_contact:
            if self.EMAIL_PATTERN.search(cleaned):
                cleaned = self.EMAIL_PATTERN.sub(
                    "[REDACTED_EMAIL]",
                    cleaned,
                )
                triggered_categories.append("email_address")

            if self.PHONE_PATTERN.search(cleaned):
                cleaned = self.PHONE_PATTERN.sub(
                    "[REDACTED_PHONE]",
                    cleaned,
                )
                triggered_categories.append("phone_number")

        restricted_categories = {
            "lumo_or_openai_api_key",
            "jwt_bearer_token",
            "password_assignment",
            "payment_card_number",
        }

        if any(
            category in restricted_categories
            for category in triggered_categories
        ):
            sensitivity = PrivacySensitivityLevel.RESTRICTED_PII
        elif triggered_categories:
            sensitivity = PrivacySensitivityLevel.CONFIDENTIAL
        else:
            sensitivity = PrivacySensitivityLevel.INTERNAL

        fingerprint = hmac.new(
            self.hmac_secret,
            f"{tenant_id}:{user_id}:{cleaned.strip().lower()}".encode(
                "utf-8"
            ),
            hashlib.sha256,
        ).hexdigest()

        if triggered_categories:
            self.audit_trail.append(
                PrivacyAuditRecord(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    operation="redact",
                    redacted_categories=triggered_categories,
                    sensitivity_level=sensitivity,
                )
            )

        return SanitizedMemoryPayload(
            clean_text=cleaned.strip(),
            sensitivity_level=sensitivity,
            redacted_categories=triggered_categories,
            contains_redactions=len(triggered_categories) > 0,
            content_fingerprint=fingerprint,
        )

    def assert_tenant_user_scope(
        self,
        tenant_id: str,
        user_id: str,
        target_tenant_id: Optional[str] = None,
        target_user_id: Optional[str] = None,
    ) -> None:
        if not tenant_id or not user_id:
            raise PermissionError(
                "Memory operation rejected: missing tenant_id or user_id context."
            )

        if (tenant_id, user_id) in self._erased_users:
            raise PermissionError(
                "Memory operation blocked: user has invoked right-to-erasure."
            )

        if (
            target_tenant_id is not None
            and target_tenant_id != tenant_id
        ):
            raise PermissionError(
                "Cross-tenant memory access violation blocked "
                f"({tenant_id} != {target_tenant_id})."
            )

        if target_user_id is not None and target_user_id != user_id:
            raise PermissionError(
                "Cross-user memory access violation blocked "
                f"({user_id} != {target_user_id})."
            )

    def pseudonymize_identifier(self, raw_id: str) -> str:
        digest = hmac.new(
            self.hmac_secret,
            raw_id.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"pseudo_{digest[:20]}"

    def record_right_to_erasure(
        self,
        tenant_id: str,
        user_id: str,
    ) -> PrivacyAuditRecord:
        self._erased_users.add((tenant_id, user_id))

        record = PrivacyAuditRecord(
            tenant_id=tenant_id,
            user_id=user_id,
            operation="right_to_erasure",
            redacted_categories=["ALL_USER_MEMORIES"],
            sensitivity_level=PrivacySensitivityLevel.RESTRICTED_PII,
        )
        self.audit_trail.append(record)
        return record
