"""
LUMO Platform — Cryptographic Session, Verification & CSRF Token Utilities
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

from app.core.config import get_settings

settings = get_settings()


def generate_secure_token(num_bytes: int = 32) -> str:
    """Generate a cryptographically secure URL-safe token."""
    return secrets.token_urlsafe(num_bytes)


def hash_token_sha256(raw_token: str) -> str:
    """Hash a session or verification token using SHA-256 before database storage."""
    if not raw_token:
        raise ValueError("Token cannot be empty.")
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_csrf_token(session_csrf_secret: str) -> str:
    """Create an HMAC-SHA256 signed CSRF token bound to the current user session."""
    msg = session_csrf_secret.encode("utf-8")
    key = settings.CSRF_SECRET_KEY.encode("utf-8")
    signature = hmac.new(key, msg, hashlib.sha256).hexdigest()
    return f"{session_csrf_secret}.{signature}"


def verify_csrf_token(provided_token: str | None, session_csrf_secret: str) -> bool:
    """Verify the provided X-CSRF-Token header against the session's CSRF secret."""
    if not provided_token or "." not in provided_token:
        return False
    expected_token = generate_csrf_token(session_csrf_secret)
    return hmac.compare_digest(provided_token, expected_token)
