from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Optional

import httpx


@dataclass
class SandboxExecutionResult:
    language: str
    stdout: str
    stderr: str
    exit_code: int
    execution_ms: int
    timed_out: bool = False


class SecurityViolationError(ValueError):
    """Raised when sandbox code attempts forbidden operations."""


class SandboxNotConfiguredError(RuntimeError):
    """Raised when isolated sandbox execution is disabled or not configured."""


class IsolatedCodeSandboxRunner:
    """
    P0-4 FIX: Host subprocess execution has been removed.
    Code execution is OFF by default (`CODE_SANDBOX_ENABLED=false`).
    When enabled, jobs are delegated strictly to an isolated container runner
    service (`CODE_SANDBOX_RUNNER_URL`) running with --network none, --read-only,
    memory/CPU/PIDs limits, and non-root UID 65534.
    """

    SUPPORTED_LANGUAGES = frozenset({"python", "javascript", "bash"})

    def __init__(
        self,
        max_output_bytes: int = 32768,
        runner_url: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        self.max_output_bytes = max_output_bytes
        self.runner_url = (
            runner_url
            if runner_url is not None
            else os.getenv("CODE_SANDBOX_RUNNER_URL", "").strip().rstrip("/")
        )
        self.enabled = (
            enabled
            if enabled is not None
            else os.getenv("CODE_SANDBOX_ENABLED", "false").strip().lower() == "true"
        )
        self.runner_secret = os.getenv("CODE_SANDBOX_RUNNER_SECRET", "").strip()

    def is_available(self) -> bool:
        return bool(self.enabled and self.runner_url)

    async def execute(
        self,
        language: str,
        source_code: str,
        stdin: Optional[str] = None,
        timeout_seconds: float = 5.0,
    ) -> SandboxExecutionResult:
        if not self.is_available():
            raise SandboxNotConfiguredError(
                "SANDBOX_NOT_CONFIGURED — Isolated code sandbox is disabled. "
                "Set CODE_SANDBOX_ENABLED=true and CODE_SANDBOX_RUNNER_URL to an isolated container runner."
            )

        clean_lang = (language or "").strip().lower()
        if clean_lang not in self.SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported sandbox language: {language}")

        bounded_timeout = max(1.0, min(float(timeout_seconds), 15.0))
        headers = {"Content-Type": "application/json"}
        if self.runner_secret:
            headers["X-Sandbox-Token"] = self.runner_secret

        start_t = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=bounded_timeout + 3.0) as client:
                resp = await client.post(
                    f"{self.runner_url}/execute",
                    headers=headers,
                    json={
                        "language": clean_lang,
                        "source_code": source_code,
                        "stdin": stdin or "",
                        "timeout_seconds": bounded_timeout,
                        "max_output_bytes": self.max_output_bytes,
                    },
                )
        except Exception as exc:
            raise SandboxNotConfiguredError(
                f"SANDBOX_UNAVAILABLE — Isolated sandbox runner unreachable: {exc}"
            ) from exc

        if resp.status_code != 200:
            raise SandboxNotConfiguredError(
                f"SANDBOX_ERROR — Runner returned HTTP {resp.status_code}"
            )

        data = resp.json()
        elapsed_ms = int(data.get("execution_ms") or (time.perf_counter() - start_t) * 1000)
        return SandboxExecutionResult(
            language=clean_lang,
            stdout=str(data.get("stdout", ""))[: self.max_output_bytes],
            stderr=str(data.get("stderr", ""))[: self.max_output_bytes],
            exit_code=int(data.get("exit_code", 1)),
            execution_ms=elapsed_ms,
            timed_out=bool(data.get("timed_out", False)),
        )


sandbox_runner = IsolatedCodeSandboxRunner()
