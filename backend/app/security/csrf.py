from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Optional

INSECURE_CSRF_SECRETS = frozenset({
    "",
    "lumo_default_csrf_secret_key_change_in_prod_32chars",
    "change-me",
})

_EPHEMERAL_DEV_CSRF_SECRET: Optional[str] = None


def get_csrf_secret_key() -> str:
    global _EPHEMERAL_DEV_CSRF_SECRET

    secret = os.getenv("CSRF_SECRET_KEY", "").strip()
    env = (os.getenv("LUMO_ENV") or os.getenv("ENVIRONMENT") or "development").strip().lower()

    if env == "production":
        if secret in INSECURE_CSRF_SECRETS or len(secret) < 32:
            raise RuntimeError(
                "Secure CSRF_SECRET_KEY (>= 32 chars) is required in production."
            )
        return secret

    if secret and secret not in INSECURE_CSRF_SECRETS:
        return secret

    if _EPHEMERAL_DEV_CSRF_SECRET is None:
        _EPHEMERAL_DEV_CSRF_SECRET = secrets.token_urlsafe(48)
    return _EPHEMERAL_DEV_CSRF_SECRET


def validate_csrf_config_on_startup() -> None:
    get_csrf_secret_key()


def generate_csrf_token(session_csrf_secret: str) -> str:
    key = get_csrf_secret_key().encode("utf-8")
    sig = hmac.new(key, session_csrf_secret.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{session_csrf_secret}.{sig}"


def verify_csrf_token(provided_token: Optional[str], session_csrf_secret: str) -> bool:
    if not provided_token or "." not in provided_token or not session_csrf_secret:
        return False
    expected = generate_csrf_token(session_csrf_secret)
    return hmac.compare_digest(provided_token, expected)
