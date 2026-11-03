
from __future__ import annotations

import os
from functools import lru_cache
from typing import List

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROHIBITED_AI_ENV_VARS = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "OPENROUTER_API_KEY",
)

PLACEHOLDER_VALUES = {
    "",
    "CHANGE_ME",
    "CHANGE_ME_GENERATE_64_CHAR_RANDOM_SECRET_KEY_FOR_SIGNING",
    "CHANGE_ME_GENERATE_64_CHAR_RANDOM_CSRF_SECRET_KEY",
    "CHANGE_ME_GENERATE_64_CHAR_RANDOM_API_KEY_PEPPER",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # Brand and environment
    LUMO_ENV: str = Field(default="development")
    LUMO_PRODUCT_NAME: str = Field(default="LUMO")
    LUMO_MAIN_PRODUCT: str = Field(default="LUMO CHAT")
    LUMO_TAGLINE: str = Field(default="Intelligence Without Limits.")
    LUMO_PARENT_ORG: str = Field(default="ProjectX Hub")
    LUMO_OFFICIAL_WEBSITE: str = Field(
        default="https://projectxhub.in"
    )
    LUMO_FOUNDER: str = Field(default="Prince Verma")

    # Network and origins
    WEB_PUBLIC_URL: str = Field(default="http://localhost:3000")
    ADMIN_PUBLIC_URL: str = Field(default="http://localhost:3001")
    DEVELOPER_PUBLIC_URL: str = Field(default="http://localhost:3002")
    API_PUBLIC_URL: str = Field(default="http://localhost:8000")
    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    CORS_ALLOWED_ORIGINS: str = Field(
        default=(
            "http://localhost:3000,"
            "http://localhost:3001,"
            "http://localhost:3002"
        )
    )

    # Database
    DATABASE_URL: str = Field(
        default=(
            "postgresql+asyncpg://lumo_user:"
            "CHANGE_ME_LOCAL_DB_PASSWORD_MIN_16_CHARS"
            "@localhost:5432/lumo_db"
        )
    )
    DATABASE_POOL_SIZE: int = Field(default=20, ge=1)
    DATABASE_MAX_OVERFLOW: int = Field(default=10, ge=0)

    # Security
    LUMO_SECRET_KEY: str = Field(
        default="CHANGE_ME_GENERATE_64_CHAR_RANDOM_SECRET_KEY_FOR_SIGNING"
    )
    CSRF_SECRET_KEY: str = Field(
        default="CHANGE_ME_GENERATE_64_CHAR_RANDOM_CSRF_SECRET_KEY"
    )
    API_KEY_HMAC_PEPPER: str = Field(
        default="CHANGE_ME_GENERATE_64_CHAR_RANDOM_API_KEY_PEPPER"
    )

    SESSION_COOKIE_NAME: str = Field(default="lumo_session")
    SESSION_COOKIE_SECURE: bool = Field(default=False)
    SESSION_COOKIE_HTTPONLY: bool = Field(default=True)
    SESSION_COOKIE_SAMESITE: str = Field(default="lax")
    SESSION_TTL_SECONDS: int = Field(default=604800, ge=300)
    EMAIL_VERIFICATION_TTL_MINUTES: int = Field(default=60, ge=1)
    PASSWORD_RESET_TTL_MINUTES: int = Field(default=30, ge=1)

    ARGON2_TIME_COST: int = Field(default=3, ge=1)
    ARGON2_MEMORY_COST: int = Field(default=65536, ge=8192)
    ARGON2_PARALLELISM: int = Field(default=4, ge=1)

    # Subsystem readiness
    AI_INFERENCE_BACKEND: str = Field(default="unconfigured")
    DEFAULT_CHAT_MODEL_ID: str = Field(
        default="qwen2.5-3b-instruct-q4_k_m"
    )
    SEARXNG_ENABLED: bool = Field(default=False)
    VISION_ENABLED: bool = Field(default=False)
    VOICE_STT_ENABLED: bool = Field(default=False)
    VOICE_TTS_ENABLED: bool = Field(default=False)
    CODE_SANDBOX_ENABLED: bool = Field(default=False)
    STORAGE_BACKEND: str = Field(default="local")
    RAZORPAY_ENABLED: bool = Field(default=False)

    # SMTP
    SMTP_ENABLED: bool = Field(default=False)
    SMTP_HOST: str = Field(default="smtp.example.com")
    SMTP_PORT: int = Field(default=587, ge=1, le=65535)
    SMTP_USER: str = Field(default="")
    SMTP_PASSWORD: str = Field(default="")
    SMTP_FROM_EMAIL: str = Field(
        default="noreply@projectxhub.in"
    )
    SMTP_USE_TLS: bool = Field(default=True)

    @property
    def cors_origins_list(self) -> List[str]:
        return [
            origin.strip().rstrip("/")
            for origin in self.CORS_ALLOWED_ORIGINS.split(",")
            if origin.strip()
        ]

    @field_validator("LUMO_ENV")
    @classmethod
    def validate_environment(cls, value: str) -> str:
        normalized = value.strip().lower()

        if normalized not in (
            "development",
            "test",
            "staging",
            "production",
        ):
            raise ValueError(
                "LUMO_ENV must be development, test, staging or production."
            )

        for variable in PROHIBITED_AI_ENV_VARS:
            if os.environ.get(variable):
                raise ValueError(
                    f"External AI inference credential '{variable}' "
                    "is prohibited by LUMO runtime policy."
                )

        return normalized

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        if self.LUMO_ENV != "production":
            return self

        secrets_to_check = {
            "LUMO_SECRET_KEY": self.LUMO_SECRET_KEY,
            "CSRF_SECRET_KEY": self.CSRF_SECRET_KEY,
            "API_KEY_HMAC_PEPPER": self.API_KEY_HMAC_PEPPER,
        }

        for name, value in secrets_to_check.items():
            if value in PLACEHOLDER_VALUES or len(value) < 32:
                raise ValueError(
                    f"{name} must be a unique, high-entropy secret "
                    "of at least 32 characters in production."
                )

        if not self.SESSION_COOKIE_SECURE:
            raise ValueError(
                "SESSION_COOKIE_SECURE must be true in production."
            )

        if not self.SESSION_COOKIE_HTTPONLY:
            raise ValueError(
                "SESSION_COOKIE_HTTPONLY must be true in production."
            )

        if self.SESSION_COOKIE_SAMESITE not in ("lax", "strict", "none"):
            raise ValueError("Invalid SESSION_COOKIE_SAMESITE setting.")

        if (
            self.SESSION_COOKIE_SAMESITE == "none"
            and not self.SESSION_COOKIE_SECURE
        ):
            raise ValueError(
                "SameSite=None cookies require Secure=true."
            )

        for origin in self.cors_origins_list:
            if not origin.startswith("https://"):
                raise ValueError(
                    "Production CORS origins must use HTTPS: "
                    f"{origin}"
                )

        for name, url in (
            ("WEB_PUBLIC_URL", self.WEB_PUBLIC_URL),
            ("ADMIN_PUBLIC_URL", self.ADMIN_PUBLIC_URL),
            ("DEVELOPER_PUBLIC_URL", self.DEVELOPER_PUBLIC_URL),
            ("API_PUBLIC_URL", self.API_PUBLIC_URL),
        ):
            if not url.startswith("https://"):
                raise ValueError(
                    f"{name} must use HTTPS in production."
                )

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
