
#!/usr/bin/env python3
"""Validate LUMO environment configuration before startup or deployment."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


REQUIRED_KEYS: Tuple[str, ...] = (
    "LUMO_ENV",
    "LUMO_PRODUCT_NAME",
    "LUMO_MAIN_PRODUCT",
    "LUMO_TAGLINE",
    "LUMO_PARENT_ORG",
    "LUMO_OFFICIAL_WEBSITE",
    "LUMO_FOUNDER",
    "WEB_PUBLIC_URL",
    "ADMIN_PUBLIC_URL",
    "DEVELOPER_PUBLIC_URL",
    "API_PUBLIC_URL",
    "API_HOST",
    "API_PORT",
    "CORS_ALLOWED_ORIGINS",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "DATABASE_URL",
    "DATABASE_POOL_SIZE",
    "DATABASE_MAX_OVERFLOW",
    "REDIS_HOST",
    "REDIS_PORT",
    "REDIS_PASSWORD",
    "REDIS_URL",
    "LUMO_SECRET_KEY",
    "CSRF_SECRET_KEY",
    "API_KEY_HMAC_PEPPER",
    "SESSION_COOKIE_NAME",
    "SESSION_COOKIE_SECURE",
    "SESSION_COOKIE_HTTPONLY",
    "SESSION_COOKIE_SAMESITE",
    "SESSION_TTL_SECONDS",
    "ARGON2_TIME_COST",
    "ARGON2_MEMORY_COST",
    "ARGON2_PARALLELISM",
    "AI_INFERENCE_BACKEND",
    "LLAMA_CPP_BASE_URL",
    "OLLAMA_BASE_URL",
    "VLLM_BASE_URL",
    "MODEL_STORAGE_DIR",
    "DEFAULT_CHAT_MODEL_ID",
    "DEFAULT_EMBEDDING_MODEL_ID",
    "DEFAULT_VISION_MODEL_ID",
    "SEARXNG_ENABLED",
    "SEARXNG_BASE_URL",
    "VISION_ENABLED",
    "VOICE_STT_ENABLED",
    "VOICE_TTS_ENABLED",
    "CODE_SANDBOX_ENABLED",
    "STORAGE_BACKEND",
    "LOCAL_STORAGE_PATH",
    "SMTP_ENABLED",
    "PAYMENT_PROVIDER",
    "RAZORPAY_ENABLED",
    "LOG_LEVEL",
)

PROHIBITED_EXTERNAL_AI_KEYS = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "OPENROUTER_API_KEY",
)

SECRET_KEYS = (
    "POSTGRES_PASSWORD",
    "REDIS_PASSWORD",
    "LUMO_SECRET_KEY",
    "CSRF_SECRET_KEY",
    "API_KEY_HMAC_PEPPER",
)

VALID_ENVIRONMENTS = {
    "development",
    "test",
    "staging",
    "production",
}

VALID_AI_BACKENDS = {
    "llama_cpp",
    "ollama",
    "vllm",
    "unconfigured",
}

VALID_STORAGE_BACKENDS = {
    "local",
    "s3",
    "unconfigured",
}

VALID_BOOLEAN_VALUES = {
    "true",
    "false",
    "1",
    "0",
    "yes",
    "no",
}

PLACEHOLDER_MARKERS = (
    "CHANGE_ME",
    "REPLACE_ME",
    "YOUR_SECRET",
    "YOUR_API_KEY",
)


def parse_dotenv(file_path: Path) -> Dict[str, str]:
    """Parse simple KEY=VALUE dotenv entries."""
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Environment file not found: {file_path}"
        )

    values: Dict[str, str] = {}

    for line_number, raw_line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        if line.startswith("export "):
            line = line[7:].strip()

        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(
                f"Invalid environment variable name at line {line_number}."
            )

        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in ("'", '"')
        ):
            value = value[1:-1]

        values[key] = value

    return values


def is_enabled(value: str) -> bool:
    return value.strip().lower() in ("true", "1", "yes")


def validate_environment(
    env_map: Dict[str, str],
) -> Tuple[List[str], List[str], Dict[str, str]]:
    errors: List[str] = []
    warnings: List[str] = []
    statuses: Dict[str, str] = {}

    for key in REQUIRED_KEYS:
        if key not in env_map:
            errors.append(
                f"Missing required environment variable: {key}"
            )

    for key in PROHIBITED_EXTERNAL_AI_KEYS:
        if env_map.get(key) or os.environ.get(key):
            errors.append(
                f"External AI inference credential is prohibited: {key}"
            )

    if env_map.get("LUMO_PRODUCT_NAME") != "LUMO":
        errors.append("LUMO_PRODUCT_NAME must be 'LUMO'.")

    if env_map.get("LUMO_PARENT_ORG") != "ProjectX Hub":
        errors.append("LUMO_PARENT_ORG must be 'ProjectX Hub'.")

    if env_map.get("LUMO_FOUNDER") != "Prince Verma":
        errors.append("LUMO_FOUNDER must be 'Prince Verma'.")

    environment = env_map.get(
        "LUMO_ENV",
        "development",
    ).strip().lower()

    if environment not in VALID_ENVIRONMENTS:
        errors.append(
            f"Invalid LUMO_ENV: {environment}"
        )

    for key in SECRET_KEYS:
        value = env_map.get(key, "")
        placeholder = any(
            marker in value.upper()
            for marker in PLACEHOLDER_MARKERS
        )

        minimum_length = 32 if key in (
            "LUMO_SECRET_KEY",
            "CSRF_SECRET_KEY",
            "API_KEY_HMAC_PEPPER",
        ) else 16

        if len(value) < minimum_length or placeholder:
            message = (
                f"{key} must be replaced with a non-placeholder "
                f"secret of at least {minimum_length} characters."
            )
            if environment in ("production", "staging"):
                errors.append(message)
            else:
                warnings.append(message)

    boolean_keys = (
        "SESSION_COOKIE_SECURE",
        "SESSION_COOKIE_HTTPONLY",
        "SEARXNG_ENABLED",
        "VISION_ENABLED",
        "VOICE_STT_ENABLED",
        "VOICE_TTS_ENABLED",
        "CODE_SANDBOX_ENABLED",
        "SMTP_ENABLED",
        "SMTP_USE_TLS",
        "RAZORPAY_ENABLED",
        "SANDBOX_NETWORK_DISABLED",
        "PROMETHEUS_ENABLED",
    )

    for key in boolean_keys:
        value = env_map.get(key)
        if value is not None and value.strip().lower() not in VALID_BOOLEAN_VALUES:
            errors.append(f"{key} must be a boolean value.")

    integer_keys = (
        "API_PORT",
        "POSTGRES_PORT",
        "REDIS_PORT",
        "DATABASE_POOL_SIZE",
        "DATABASE_MAX_OVERFLOW",
        "SESSION_TTL_SECONDS",
        "ARGON2_TIME_COST",
        "ARGON2_MEMORY_COST",
        "ARGON2_PARALLELISM",
    )

    for key in integer_keys:
        if key not in env_map:
            continue
        try:
            number = int(env_map[key])
            if number <= 0 and key not in ("DATABASE_MAX_OVERFLOW",):
                raise ValueError
            if key == "DATABASE_MAX_OVERFLOW" and number < 0:
                raise ValueError
            if key.endswith("_PORT") and number > 65535:
                raise ValueError
        except ValueError:
            errors.append(f"{key} must contain a valid integer.")

    ai_backend = env_map.get(
        "AI_INFERENCE_BACKEND",
        "unconfigured",
    ).strip().lower()

    if ai_backend not in VALID_AI_BACKENDS:
        errors.append(
            f"Unsupported AI_INFERENCE_BACKEND: {ai_backend}"
        )
    elif ai_backend == "unconfigured":
        statuses["AI Inference Engine"] = "MODEL NOT CONFIGURED"
    else:
        model_dir = Path(
            env_map.get("MODEL_STORAGE_DIR", "./models/weights")
        )
        has_weights = (
            model_dir.is_dir()
            and any(
                path.is_file()
                and path.suffix.lower() in (
                    ".gguf",
                    ".safetensors",
                    ".bin",
                )
                for path in model_dir.rglob("*")
            )
        )

        if ai_backend == "llama_cpp" and not has_weights:
            statuses["AI Inference Engine"] = (
                "MODEL NOT CONFIGURED — model weights not found"
            )
        else:
            statuses["AI Inference Engine"] = (
                f"BACKEND SELECTED ({ai_backend}); "
                "runtime health check still required"
            )

    if is_enabled(env_map.get("SEARXNG_ENABLED", "false")):
        statuses["LUMO Search"] = (
            "ENABLED; endpoint health check still required"
        )
    else:
        statuses["LUMO Search"] = "AI SERVICE UNAVAILABLE"

    for feature, key in (
        ("LUMO Vision", "VISION_ENABLED"),
        ("LUMO Voice STT", "VOICE_STT_ENABLED"),
        ("LUMO Voice TTS", "VOICE_TTS_ENABLED"),
    ):
        statuses[feature] = (
            "ENABLED; model health check still required"
            if is_enabled(env_map.get(key, "false"))
            else "MODEL NOT CONFIGURED"
        )

    if is_enabled(env_map.get("CODE_SANDBOX_ENABLED", "false")):
        statuses["Code Sandbox"] = (
            "ENABLED FLAG SET; isolation runtime must be verified"
        )
    else:
        statuses["Code Sandbox"] = "FEATURE NOT ENABLED"

    if is_enabled(env_map.get("RAZORPAY_ENABLED", "false")):
        payment_keys = (
            "RAZORPAY_KEY_ID",
            "RAZORPAY_KEY_SECRET",
            "RAZORPAY_WEBHOOK_SECRET",
        )
        missing = [key for key in payment_keys if not env_map.get(key)]

        if missing:
            errors.append(
                "RAZORPAY_ENABLED=true requires: "
                + ", ".join(missing)
            )
        else:
            statuses["Billing"] = (
                "CREDENTIALS PRESENT; payment test still required"
            )
    else:
        statuses["Billing"] = "PAYMENT PROVIDER NOT CONFIGURED"

    storage = env_map.get(
        "STORAGE_BACKEND",
        "unconfigured",
    ).strip().lower()

    if storage not in VALID_STORAGE_BACKENDS:
        errors.append(f"Unsupported STORAGE_BACKEND: {storage}")
    elif storage == "unconfigured":
        statuses["Library Storage"] = "STORAGE SERVICE UNAVAILABLE"
    else:
        statuses["Library Storage"] = (
            f"BACKEND SELECTED ({storage}); write test still required"
        )

    if environment == "production":
        if not is_enabled(
            env_map.get("SESSION_COOKIE_SECURE", "false")
        ):
            errors.append(
                "SESSION_COOKIE_SECURE must be true in production."
            )

        if not is_enabled(
            env_map.get("SESSION_COOKIE_HTTPONLY", "false")
        ):
            errors.append(
                "SESSION_COOKIE_HTTPONLY must be true in production."
            )

        for key in (
            "WEB_PUBLIC_URL",
            "ADMIN_PUBLIC_URL",
            "DEVELOPER_PUBLIC_URL",
            "API_PUBLIC_URL",
        ):
            if not env_map.get(key, "").startswith("https://"):
                errors.append(
                    f"{key} must use HTTPS in production."
                )

        origins = [
            origin.strip()
            for origin in env_map.get(
                "CORS_ALLOWED_ORIGINS",
                "",
            ).split(",")
            if origin.strip()
        ]

        for origin in origins:
            if not origin.startswith("https://"):
                errors.append(
                    f"Production CORS origin must use HTTPS: {origin}"
                )

    return errors, warnings, statuses


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate LUMO environment configuration."
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Environment file to validate.",
    )
    parser.add_argument(
        "--allow-example",
        action="store_true",
        help="Use .env.example when .env is missing.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    target_path = Path(args.env_file)

    if not target_path.is_absolute():
        target_path = repo_root / target_path

    if not target_path.exists() and args.allow_example:
        target_path = repo_root / ".env.example"

    try:
        env_map = parse_dotenv(target_path)
        errors, warnings, statuses = validate_environment(env_map)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print("=" * 72)
    print(f"LUMO ENVIRONMENT VALIDATION: {target_path.name}")
    print("=" * 72)

    for subsystem, result in statuses.items():
        print(f"[STATUS] {subsystem}: {result}")

    for warning in warnings:
        print(f"[WARNING] {warning}")

    for error in errors:
        print(f"[ERROR] {error}")

    if errors:
        print("\nRESULT: FAILED")
        return 1

    print("\nRESULT: PASSED")
    print(
        "Note: Configuration validation does not prove that "
        "databases, models, email, or payment services are reachable."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
