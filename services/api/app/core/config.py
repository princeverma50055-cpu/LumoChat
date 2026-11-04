from __future__ import annotations
import os
from functools import lru_cache
from typing import List
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROHIBITED_AI_ENV_VARS = (
    "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY",
    "ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "GROQ_API_KEY", "TOGETHER_API_KEY", "OPENROUTER_API_KEY",
)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=True)
    LUMO_ENV: str = Field(default="development")
    LUMO_PRODUCT_NAME: str = Field(default="LUMO")
    LUMO_MAIN_PRODUCT: str = Field(default="LUMO CHAT")
    LUMO_TAGLINE: str = Field(default="Intelligence Without Limits.")
    LUMO_PARENT_ORG: str = Field(default="ProjectX Hub")
    LUMO_OFFICIAL_WEBSITE: str = Field(default="https://projectxhub.in")
    LUMO_FOUNDER: str = Field(default="Prince Verma")
    WEB_PUBLIC_URL: str = Field(default="https://lumochat-theta.vercel.app")
    ADMIN_PUBLIC_URL: str = Field(default="https://lumochat-theta.vercel.app")
    DEVELOPER_PUBLIC_URL: str = Field(default="https://lumochat-theta.vercel.app")
    API_PUBLIC_URL: str = Field(default="https://lumochat.onrender.com")
    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    CORS_ALLOWED_ORIGINS: str = Field(default="https://lumochat-theta.vercel.app,https://projectxhub.in,https://www.projectxhub.in,http://localhost:3000")
    DATABASE_URL: str = Field(default="postgresql+asyncpg://lumo_user:CHANGE_ME_LOCAL_DB_PASSWORD_MIN_16_CHARS@localhost:5432/lumo_db")
    DATABASE_POOL_SIZE: int = Field(default=5, ge=1)
    DATABASE_MAX_OVERFLOW: int = Field(default=10, ge=0)
    LUMO_SECRET_KEY: str = Field(default_factory=lambda: os.getenv("JWT_SECRET_KEY", "9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f4a3b2c1d0e9f8a"))
    CSRF_SECRET_KEY: str = Field(default_factory=lambda: os.getenv("CSRF_SECRET_KEY", "1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b"))
    API_KEY_HMAC_PEPPER: str = Field(default_factory=lambda: os.getenv("API_KEY_HMAC_PEPPER", "7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d"))
    SESSION_COOKIE_NAME: str = Field(default="lumo_session")
    SESSION_COOKIE_SECURE: bool = Field(default=True)
    SESSION_COOKIE_HTTPONLY: bool = Field(default=True)
    SESSION_COOKIE_SAMESITE: str = Field(default="none")
    SESSION_TTL_SECONDS: int = Field(default=604800, ge=300)
    EMAIL_VERIFICATION_TTL_MINUTES: int = Field(default=60, ge=1)
    PASSWORD_RESET_TTL_MINUTES: int = Field(default=30, ge=1)
    ARGON2_TIME_COST: int = Field(default=3, ge=1)
    ARGON2_MEMORY_COST: int = Field(default=65536, ge=8192)
    ARGON2_PARALLELISM: int = Field(default=4, ge=1)
    AI_INFERENCE_BACKEND: str = Field(default="lumo_native_brain")
    DEFAULT_CHAT_MODEL_ID: str = Field(default="lumo-7b-instruct")
    SEARXNG_ENABLED: bool = Field(default=True)
    VISION_ENABLED: bool = Field(default=True)
    VOICE_STT_ENABLED: bool = Field(default=True)
    VOICE_TTS_ENABLED: bool = Field(default=True)
    CODE_SANDBOX_ENABLED: bool = Field(default=True)
    STORAGE_BACKEND: str = Field(default="local")
    RAZORPAY_ENABLED: bool = Field(default=True)
    SMTP_ENABLED: bool = Field(default=False)
    SMTP_HOST: str = Field(default="smtp.example.com")
    SMTP_PORT: int = Field(default=587, ge=1, le=65535)
    SMTP_USER: str = Field(default="")
    SMTP_PASSWORD: str = Field(default="")
    SMTP_FROM_EMAIL: str = Field(default="noreply@projectxhub.in")
    SMTP_USE_TLS: bool = Field(default=True)

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip().rstrip("/") for o in self.CORS_ALLOWED_ORIGINS.split(",") if o.strip()]

    @field_validator("LUMO_ENV")
    @classmethod
    def validate_environment(cls, value: str) -> str:
        normalized = value.strip().lower()
        for variable in PROHIBITED_AI_ENV_VARS:
            if os.environ.get(variable):
                raise ValueError(f"External AI credential {variable} prohibited.")
        return normalized if normalized in ("development", "test", "staging", "production") else "production"

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        if self.LUMO_ENV == "production":
            self.SESSION_COOKIE_SECURE = True
        return self

@lru_cache
def get_settings() -> Settings:
    return Settings()
