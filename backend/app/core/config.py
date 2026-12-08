from __future__ import annotations

from functools import lru_cache
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LumoSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Environment
    ENVIRONMENT: str = Field(default="development")
    LOG_LEVEL: str = Field(default="INFO")
    LUMO_AUTO_CREATE_TABLES: bool = Field(default=False)
    LUMO_AUTO_SEED: bool = Field(default=False)

    # Database & Cache
    DATABASE_URL: str = Field(default="postgresql+asyncpg://lumo_admin:lumo_dev@localhost:5432/lumo_dev")
    REDIS_URL: str = Field(default="")

    # Security
    JWT_SECRET_KEY: str = Field(default="")
    CSRF_SECRET_KEY: str = Field(default="")
    CORS_ALLOWED_ORIGINS: str = Field(
        default="https://lumochat-theta.vercel.app,https://projectxhub.in,https://www.projectxhub.in,http://localhost:3000"
    )
    TRUSTED_HOSTS: str = Field(
        default="localhost,127.0.0.1,testserver,*.onrender.com,projectxhub.in,*.projectxhub.in"
    )
    COOKIE_SECURE: bool = Field(default=True)
    COOKIE_CROSS_SITE: bool = Field(default=False)
    SESSION_TTL_SECONDS: int = Field(default=604800)
    MAX_REQUEST_BODY_BYTES: int = Field(default=20_971_520)

    # NVIDIA NIM Shared Inference (Nemotron 3 Ultra 550B across all 4 LUMO tiers)
    NVIDIA_API_KEY: str = Field(default="")
    NVIDIA_API_BASE_URL: str = Field(default="https://integrate.api.nvidia.com/v1")
    NVIDIA_MODEL_ID: str = Field(default="nvidia/nemotron-3-ultra-550b-a55b")
    NVIDIA_DEFAULT_TEMPERATURE: float = Field(default=1.0)
    NVIDIA_DEFAULT_TOP_P: float = Field(default=0.95)
    NVIDIA_ENABLE_THINKING: bool = Field(default=True)
    NVIDIA_REQUEST_TIMEOUT_SECONDS: float = Field(default=180.0)
    NVIDIA_ARGON_MAX_TOKENS: str = Field(default="")
    NVIDIA_ARGON_MAX_CONTINUATIONS: int = Field(default=6)

    # Self-Hosted Inference & Tools
    LUMO_INFERENCE_BACKEND: str = Field(default="unconfigured")
    LUMO_INFERENCE_BASE_URL: str = Field(default="")
    LUMO_INFERENCE_API_KEY: str = Field(default="")
    LUMO_INFERENCE_ALLOWED_HOSTS: str = Field(
        default="localhost,127.0.0.1,vllm,ollama,llama-cpp,integrate.api.nvidia.com"
    )
    LUMO_DEFAULT_MODEL_ID: str = Field(default="lumo-pro")
    LUMO_EMBEDDING_URL: str = Field(default="")
    LUMO_SEARXNG_URL: str = Field(default="")
    LUMO_IMAGE_GEN_URL: str = Field(default="")

    # Isolated Sandbox
    CODE_SANDBOX_ENABLED: bool = Field(default=False)
    CODE_SANDBOX_RUNNER_URL: str = Field(default="")
    CODE_SANDBOX_RUNNER_SECRET: str = Field(default="")

    # Billing (Razorpay)
    RAZORPAY_KEY_ID: str = Field(default="")
    RAZORPAY_KEY_SECRET: str = Field(default="")
    RAZORPAY_WEBHOOK_SECRET: str = Field(default="")

    # Email (SMTP)
    SMTP_HOST: str = Field(default="")

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.strip().lower() == "production"

    @property
    def nvidia_configured(self) -> bool:
        return bool(self.NVIDIA_API_KEY.strip())

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ALLOWED_ORIGINS.split(",") if o.strip()]

    @property
    def trusted_hosts_list(self) -> List[str]:
        return [h.strip() for h in self.TRUSTED_HOSTS.split(",") if h.strip()]

    @property
    def allowed_inference_hosts(self) -> List[str]:
        return [h.strip().lower() for h in self.LUMO_INFERENCE_ALLOWED_HOSTS.split(",") if h.strip()]


@lru_cache(maxsize=1)
def get_settings() -> LumoSettings:
    return LumoSettings()
