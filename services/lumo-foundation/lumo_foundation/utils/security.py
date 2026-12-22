"""Security and privacy controls for LUMO Pro training, artifacts, and serving."""

from __future__ import annotations

import hmac
import ipaddress
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse


class SecurityViolationError(PermissionError):
    """Raised when a path, URL, upload, environment, or training request violates security policy."""


FORBIDDEN_EXTERNAL_AI_HOSTS: frozenset[str] = frozenset({
    "api.openai.com",
    "generativelanguage.googleapis.com",
    "api.anthropic.com",
    "api.groq.com",
    "openrouter.ai",
    "integrate.api.nvidia.com",
    "api.cloudflare.com",
    "pollinations.ai",
    "text.pollinations.ai",
    "image.pollinations.ai",
    "api.together.xyz",
    "api.cohere.ai",
    "api.mistral.ai",
    "api-inference.huggingface.co",
})

CLOUD_METADATA_HOSTS: frozenset[str] = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "169.254.169.254",
    "100.100.100.200",
})

ALLOWED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({
    ".txt",
    ".md",
    ".json",
    ".jsonl",
    ".csv",
    ".pdf",
})

FORBIDDEN_UPLOAD_EXTENSIONS: frozenset[str] = frozenset({
    ".py",
    ".pyc",
    ".pyo",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
    ".sh",
    ".bash",
    ".zsh",
    ".bat",
    ".cmd",
    ".ps1",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".js",
    ".mjs",
    ".cjs",
    ".html",
    ".htm",
    ".svg",
})

PRIVATE_TRAINING_DIR_NAMES: frozenset[str] = frozenset({
    "raw",
    "processed",
    "tokenized",
    "checkpoints",
    "runs",
    ".git",
    ".env",
})

_SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{12,}", re.I), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED_JWT]"),
    (re.compile(r"\b(?:sk-(?:proj-|or-v1-)?[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{25,}|nvapi-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|cfut_[A-Za-z0-9_-]{16,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(password|passwd|secret|api[_-]?key|auth[_-]?token|service[_-]?role[_-]?key)\s*[:=]\s*([^\s,;\"']{4,})"), r"\1=[REDACTED_SECRET]"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:\s/]+:)([^@\s/]+)(@)"), r"\1[REDACTED_DB_PASSWORD]\3"),
)

_WEAK_SECRET_PLACEHOLDERS = {
    "",
    "changeme",
    "secret",
    "dev",
    "test",
    "password",
    "replace_with_64_hex_char_random_secret",
}

_FORBIDDEN_EXTERNAL_ENV_KEYS = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "NVIDIA_API_KEY",
    "CLOUDFLARE_API_TOKEN",
)


def resolve_safe_path(
    base_dir: str | Path,
    user_path: str | Path,
    *,
    allow_symlinks: bool = False,
    block_private_training_dirs: bool = False,
) -> Path:
    """Resolve `user_path` strictly inside `base_dir`, blocking traversal and symlink escapes."""
    raw_str = str(user_path)
    if not raw_str.strip():
        raise SecurityViolationError("File path must be non-empty.")
    if "\x00" in raw_str:
        raise SecurityViolationError("Null byte detected in file path.")

    root = Path(base_dir).resolve()
    candidate_raw = Path(raw_str)
    if candidate_raw.is_absolute():
        candidate = candidate_raw
    else:
        candidate = root / candidate_raw

    # Check symlink components before resolving if symlinks are disallowed
    if not allow_symlinks:
        probe = candidate
        while True:
            if probe.is_symlink():
                raise SecurityViolationError(f"Symlink path rejected by security policy: {probe}")
            if probe == root or probe == probe.parent:
                break
            probe = probe.parent

    resolved = candidate.resolve()
    try:
        rel = resolved.relative_to(root)
    except ValueError as exc:
        raise SecurityViolationError(
            f"Path traversal blocked: {user_path!r} escapes allowed root {root}."
        ) from exc

    if block_private_training_dirs:
        for part in rel.parts:
            if part.lower() in PRIVATE_TRAINING_DIR_NAMES or part.startswith(".env"):
                raise SecurityViolationError(
                    f"Access to private training/dataset directory {part!r} is forbidden over public routes."
                )

    return resolved


def validate_upload_metadata(
    filename: str,
    size_bytes: int,
    *,
    max_size_bytes: int = 10 * 1024 * 1024,
    allowed_extensions: frozenset[str] = ALLOWED_DOCUMENT_EXTENSIONS,
) -> str:
    """Validate uploaded filename and size; strictly blocks Python/pickle/executable uploads."""
    if not filename or not filename.strip():
        raise SecurityViolationError("Uploaded filename must be non-empty.")
    if "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename:
        raise SecurityViolationError(f"Unsafe upload filename rejected: {filename!r}")
    if size_bytes < 0:
        raise SecurityViolationError("Upload size cannot be negative.")
    if size_bytes == 0:
        raise SecurityViolationError("Empty file uploads are rejected.")
    if size_bytes > max_size_bytes:
        raise SecurityViolationError(
            f"Uploaded file ({size_bytes:,} bytes) exceeds maximum limit ({max_size_bytes:,} bytes)."
        )

    suffix = Path(filename).suffix.lower()
    if suffix in FORBIDDEN_UPLOAD_EXTENSIONS:
        raise SecurityViolationError(
            f"Upload extension {suffix!r} is strictly forbidden (executable/code/pickle policy)."
        )
    if suffix not in allowed_extensions:
        raise SecurityViolationError(
            f"Upload extension {suffix!r} is not in allowlist {sorted(allowed_extensions)}."
        )
    return Path(filename).name


def redact_secrets_from_text(text: str, extra_secrets: list[str] | None = None) -> str:
    """Scrub API keys, bearer tokens, JWTs, DB passwords, and explicit secrets from text/logs."""
    if not text:
        return text
    out = text
    for pattern, repl in _SECRET_REDACTION_PATTERNS:
        out = pattern.sub(repl, out)
    if extra_secrets:
        for secret in extra_secrets:
            clean = (secret or "").strip()
            if len(clean) >= 6:
                out = out.replace(clean, "[REDACTED_SECRET]")
    return out


class SecretRedactingLogFilter(logging.Filter):
    """Logging filter that guarantees secrets never appear in emitted log records."""

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        super().__init__()
        self.extra_secrets = list(extra_secrets or [])

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            scrubbed = redact_secrets_from_text(rendered, extra_secrets=self.extra_secrets)
            record.msg = scrubbed
            record.args = ()
        except Exception:
            record.msg = "[LOG_REDACTION_FALLBACK]"
            record.args = ()
        return True


def configure_secret_redacting_logger(
    name: str,
    extra_secrets: list[str] | None = None,
) -> logging.Logger:
    """Attach SecretRedactingLogFilter idempotently to a named logger."""
    log = logging.getLogger(name)
    if not any(isinstance(f, SecretRedactingLogFilter) for f in log.filters):
        log.addFilter(SecretRedactingLogFilter(extra_secrets=extra_secrets))
    return log


def assert_no_external_ai_provider_url(
    url: str,
    *,
    allow_loopback_only: bool = False,
    allowed_hosts: frozenset[str] | None = None,
) -> str:
    """Validate URLs against external AI provider policy and cloud metadata SSRF targets."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise SecurityViolationError("URL must be non-empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise SecurityViolationError(f"Disallowed URL scheme {parsed.scheme!r}; use http or https.")
    host = (parsed.hostname or "").lower()
    if not host:
        raise SecurityViolationError("URL is missing hostname.")

    if host in CLOUD_METADATA_HOSTS:
        raise SecurityViolationError(f"SSRF blocked: cloud metadata host {host!r} is forbidden.")

    for forbidden in FORBIDDEN_EXTERNAL_AI_HOSTS:
        if host == forbidden or host.endswith(f".{forbidden}"):
            raise SecurityViolationError(
                f"External third-party AI provider host {host!r} is strictly forbidden."
            )

    # Check numeric IP addresses for link-local metadata ranges (169.254.0.0/16, fe80::/10)
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
            raise SecurityViolationError(f"SSRF blocked: disallowed IP range {host!r}.")
        if allow_loopback_only and not ip_obj.is_loopback:
            raise SecurityViolationError(f"Non-loopback IP {host!r} blocked by local-only policy.")
    except ValueError:
        if allow_loopback_only and host not in {"localhost"}:
            raise SecurityViolationError(f"Non-loopback host {host!r} blocked by local-only policy.")

    if allowed_hosts is not None and host not in allowed_hosts:
        raise SecurityViolationError(
            f"Host {host!r} is not in allowed_hosts allowlist {sorted(allowed_hosts)}."
        )

    return cleaned


@dataclass(frozen=True)
class TrainingResourceLimits:
    """Hard resource bounds enforced before authorizing any training job."""

    max_steps: int = 50_000
    max_batch_size: int = 64
    max_seq_len: int = 2048
    max_parameters: int = 600_000_000
    allowed_roles: tuple[str, ...] = ("owner", "admin")


@dataclass(frozen=True)
class TrainingJobRequest:
    """Structured training job authorization request."""

    actor_id: str
    actor_role: str
    auth_token: str | None
    requested_steps: int
    requested_batch_size: int
    requested_seq_len: int
    requested_parameters: int


def authorize_training_job(
    request: TrainingJobRequest,
    *,
    training_enabled: bool | None = None,
    expected_auth_token: str | None = None,
    limits: TrainingResourceLimits | None = None,
) -> dict[str, Any]:
    """Verify explicit authorization and resource ceilings before starting any training job.

    Blocks untrusted users, disabled training environments, invalid tokens, and
    runaway compute requests.
    """
    lim = limits or TrainingResourceLimits()
    enabled = (
        training_enabled
        if training_enabled is not None
        else os.getenv("LUMO_TRAINING_ENABLED", "false").strip().lower() == "true"
    )
    if not enabled:
        raise SecurityViolationError(
            "TRAINING_DISABLED: Training jobs are disabled in this environment "
            "(set LUMO_TRAINING_ENABLED=true only on authorized training hosts)."
        )

    if not request.actor_id.strip():
        raise SecurityViolationError("UNAUTHORIZED_TRAINING: Missing actor_id.")

    if request.actor_role.strip().lower() not in lim.allowed_roles:
        raise SecurityViolationError(
            f"UNAUTHORIZED_TRAINING: Role {request.actor_role!r} is not permitted to launch training "
            f"(requires one of {list(lim.allowed_roles)})."
        )

    configured_token = (
        expected_auth_token
        if expected_auth_token is not None
        else os.getenv("LUMO_TRAINING_AUTH_TOKEN", "").strip()
    )
    if not configured_token or len(configured_token) < 16:
        raise SecurityViolationError(
            "TRAINING_AUTH_MISCONFIGURED: LUMO_TRAINING_AUTH_TOKEN must be at least 16 characters."
        )
    provided_token = (request.auth_token or "").strip()
    if not hmac.compare_digest(provided_token, configured_token):
        raise SecurityViolationError("UNAUTHORIZED_TRAINING: Invalid training authorization token.")

    if request.requested_steps < 1 or request.requested_steps > lim.max_steps:
        raise SecurityViolationError(
            f"RESOURCE_LIMIT_EXCEEDED: requested_steps={request.requested_steps} outside [1, {lim.max_steps}]."
        )
    if request.requested_batch_size < 1 or request.requested_batch_size > lim.max_batch_size:
        raise SecurityViolationError(
            f"RESOURCE_LIMIT_EXCEEDED: requested_batch_size={request.requested_batch_size} outside [1, {lim.max_batch_size}]."
        )
    if request.requested_seq_len < 8 or request.requested_seq_len > lim.max_seq_len:
        raise SecurityViolationError(
            f"RESOURCE_LIMIT_EXCEEDED: requested_seq_len={request.requested_seq_len} outside [8, {lim.max_seq_len}]."
        )
    if request.requested_parameters < 1 or request.requested_parameters > lim.max_parameters:
        raise SecurityViolationError(
            f"RESOURCE_LIMIT_EXCEEDED: requested_parameters={request.requested_parameters:,} "
            f"exceeds limit {lim.max_parameters:,}."
        )

    return {
        "authorized": True,
        "actor_id": request.actor_id,
        "actor_role": request.actor_role,
        "limits_enforced": asdict(lim),
    }


@dataclass(frozen=True)
class EnvValidationResult:
    valid: bool
    environment: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_production_env(env: Mapping[str, str] | None = None) -> EnvValidationResult:
    """Validate environment configuration for security hygiene and independence compliance."""
    source = env if env is not None else os.environ
    environment = source.get("ENVIRONMENT", "development").strip().lower() or "development"
    is_prod = environment == "production"

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check secrets in production
    for key in ("JWT_SECRET_KEY", "CSRF_SECRET_KEY"):
        val = source.get(key, "").strip()
        if is_prod:
            if len(val) < 32 or val.lower() in _WEAK_SECRET_PLACEHOLDERS:
                errors.append(f"{key} must be a strong >=32-character secret in production.")
        elif not val:
            warnings.append(f"{key} is unset (acceptable for local tests only).")

    if is_prod:
        if source.get("COOKIE_SECURE", "true").strip().lower() != "true":
            errors.append("COOKIE_SECURE must be 'true' in production.")
        if source.get("LUMO_PRO_VERIFY_CHECKSUMS", "true").strip().lower() != "true":
            errors.append("LUMO_PRO_VERIFY_CHECKSUMS must remain 'true' in production.")
        if source.get("LUMO_PRO_REQUIRE_TRAINED", "true").strip().lower() != "true":
            errors.append("LUMO_PRO_REQUIRE_TRAINED must remain 'true' in production.")
        if source.get("LUMO_TRAINING_ENABLED", "false").strip().lower() == "true":
            warnings.append(
                "LUMO_TRAINING_ENABLED=true on a production environment; keep web serving and training hosts isolated."
            )

    # 2. Verify no external third-party AI provider keys are active in runtime env
    for ext_key in _FORBIDDEN_EXTERNAL_ENV_KEYS:
        if source.get(ext_key, "").strip():
            msg = (
                f"External AI provider secret {ext_key} is set in environment. "
                "Remove external AI provider credentials from LUMO Pro runtime."
            )
            if is_prod:
                errors.append(msg)
            else:
                warnings.append(msg)

    # 3. Validate any configured embedding / inference URLs against external provider policy
    for url_key in ("LUMO_INFERENCE_BASE_URL", "LUMO_EMBEDDING_URL"):
        raw_url = source.get(url_key, "").strip()
        if raw_url:
            try:
                assert_no_external_ai_provider_url(raw_url)
            except SecurityViolationError as exc:
                errors.append(f"{url_key}: {exc}")

    return EnvValidationResult(
        valid=(len(errors) == 0),
        environment=environment,
        errors=errors,
        warnings=warnings,
    )
