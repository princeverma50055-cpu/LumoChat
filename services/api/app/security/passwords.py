"""
LUMO Platform — Argon2id Password Hashing Engine (with PBKDF2-HMAC-SHA256 Fallback)
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

Never stores plain-text passwords. Uses Argon2id (Type.ID via PasswordHasher) with
configurable time, memory, and parallelism parameters, plus constant-time PBKDF2-HMAC-SHA256
fallback when argon2-cffi is unavailable.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

from app.core.config import get_settings

settings = get_settings()

try:
    from argon2 import PasswordHasher, Type
    from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

    _hasher = PasswordHasher(
        time_cost=settings.ARGON2_TIME_COST,
        memory_cost=settings.ARGON2_MEMORY_COST,
        parallelism=settings.ARGON2_PARALLELISM,
        hash_len=32,
        salt_len=16,
        type=Type.ID,
    )
    _HAS_ARGON2 = True
except ImportError:
    _hasher = None
    _HAS_ARGON2 = False


def _pbkdf2_hash(plain_password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt.encode("utf-8"), 260000)
    return f"pbkdf2_sha256$260000${salt}${dk.hex()}"


def _pbkdf2_verify(plain_password: str, password_hash: str) -> bool:
    try:
        _, iterations_s, salt, digest_hex = password_hash.split("$", 3)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            plain_password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iterations_s),
        )
        return hmac.compare_digest(dk.hex(), digest_hex)
    except Exception:
        return False


DUMMY_ARGON2ID_HASH: str = (
    _hasher.hash("LumoTimingDefenseDummyPassword!2026")
    if _HAS_ARGON2 and _hasher is not None
    else _pbkdf2_hash("LumoTimingDefenseDummyPassword!2026")
)


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using Argon2id (or PBKDF2-HMAC-SHA256 fallback)."""
    if not plain_password:
        raise ValueError("Password cannot be empty.")
    if _HAS_ARGON2 and _hasher is not None:
        return _hasher.hash(plain_password)
    return _pbkdf2_hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plain-text password against an Argon2id or PBKDF2 hash in constant time."""
    if not plain_password or not password_hash:
        return False
    if password_hash.startswith("pbkdf2_sha256$"):
        return _pbkdf2_verify(plain_password, password_hash)
    if _HAS_ARGON2 and _hasher is not None:
        try:
            return _hasher.verify(password_hash, plain_password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False
    return False


def check_needs_rehash(password_hash: str) -> bool:
    """Check if an existing password hash needs upgrading to current Argon2id parameters."""
    if password_hash.startswith("pbkdf2_sha256$"):
        return _HAS_ARGON2
    if _HAS_ARGON2 and _hasher is not None:
        try:
            return _hasher.check_needs_rehash(password_hash)
        except InvalidHashError:
            return True
    return False
