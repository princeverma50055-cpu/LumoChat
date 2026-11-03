from __future__ import annotations

import hashlib
import hmac
import secrets

try:
    from passlib.context import CryptContext  # type: ignore

    _pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
except ImportError:
    _pwd_context = None


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt (or PBKDF2-HMAC-SHA256 fallback)."""
    if not plain_password:
        raise ValueError("Password cannot be empty.")
    if _pwd_context is not None:
        return _pwd_context.hash(plain_password)
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return f"pbkdf2_sha256$200000${salt}${dk.hex()}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt or PBKDF2 hash."""
    if not plain_password or not hashed_password:
        return False
    if hashed_password.startswith("pbkdf2_sha256$"):
        try:
            _, iter_str, salt, expected_hex = hashed_password.split("$", 3)
            dk = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt.encode("utf-8"),
                int(iter_str),
            )
            return hmac.compare_digest(dk.hex(), expected_hex)
        except Exception:
            return False
    if _pwd_context is not None:
        return _pwd_context.verify(plain_password, hashed_password)
    return False
