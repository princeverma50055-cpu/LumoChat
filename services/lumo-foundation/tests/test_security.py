
* **VALIDATION:** Confirm file exists at `docs/LUMO_SECURITY_GUIDE.md`.
* **INTEGRATION:** Part 13 & Part 19 mandatory security documentation.

---

### FILE: `services/lumo-foundation/tests/test_security.py`
* **ACTION:** ADD
* **PURPOSE:** Mandatory Part 17 security test suite verifying: (1) zero external AI provider network calls during local inference, (2) missing/untrained model honest error codes, (3) unauthorized training and runaway compute limits blocked, (4) unsafe file paths, symlink escapes, and `.py`/`.pkl` uploads rejected, (5) secrets scrubbed from logs and audit trails, and (6) production env validation.
* **DEPENDENCIES:** `io`, `json`, `logging`, `socket`, `pathlib`, `pytest`, `torch`, `lumo_foundation.{checkpointing,inference,model,tokenizer,training,utils}`.
* **COMPLETE CODE:**

```python
"""Mandatory security, privacy, isolation, and anti-external-provider tests for LUMO Pro."""

from __future__ import annotations

import io
import json
import logging
import socket
from pathlib import Path

import pytest
import torch

from lumo_foundation.checkpointing import LumoCheckpointManager
from lumo_foundation.inference import (
    GenerationConfig,
    InferenceError,
    InferenceStatusCode,
    LumoInferenceConfig,
    LumoInferenceEngine,
)
from lumo_foundation.model import LumoProForCausalLM, get_preset_config
from lumo_foundation.tokenizer import (
    LumoTokenizer,
    TokenizerTrainingConfig,
    train_lumo_tokenizer,
)
from lumo_foundation.training import (
    TrainingConfig,
    build_adamw_optimizer,
    create_warmup_cosine_scheduler,
    seed_everything,
)
from lumo_foundation.utils import (
    InferenceTelemetryMonitor,
    LumoAuditLogger,
    SecretRedactingLogFilter,
    SecurityViolationError,
    TrainingJobRequest,
    TrainingResourceLimits,
    assert_no_external_ai_provider_url,
    authorize_training_job,
    redact_secrets_from_text,
    resolve_safe_path,
    validate_production_env,
    validate_upload_metadata,
)


def test_external_provider_urls_and_ssrf_are_blocked() -> None:
    forbidden_targets = [
        "https://api.openai.com/v1/chat/completions",
        "https://generativelanguage.googleapis.com/v1beta/models",
        "https://api.anthropic.com/v1/messages",
        "https://api.groq.com/openai/v1/chat/completions",
        "https://openrouter.ai/api/v1/chat/completions",
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "https://api.cloudflare.com/client/v4/accounts/123/ai/run/model",
        "https://text.pollinations.ai/prompt",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
    ]
    for url in forbidden_targets:
        with pytest.raises(SecurityViolationError):
            assert_no_external_ai_provider_url(url)

    assert (
        assert_no_external_ai_provider_url("http://127.0.0.1:8080/v1", allow_loopback_only=True)
        == "http://127.0.0.1:8080/v1"
    )


def test_local_inference_makes_zero_outbound_network_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove LUMO Pro loads and generates locally with all outbound sockets hard-blocked."""
    corpus = tmp_path / "sec_corpus.jsonl"
    corpus.write_text(
        "\n".join(json.dumps({"text": "LUMO Pro executes completely offline."}) for _ in range(10)) + "\n",
        encoding="utf-8",
    )
    tok_dir = tmp_path / "tokenizer"
    train_lumo_tokenizer(
        corpus_paths=[corpus],
        output_dir=tok_dir,
        config=TokenizerTrainingConfig(tokenizer_version="lumo-sec-tok", vocab_size=320, min_frequency=2),
    )
    tok = LumoTokenizer.load(tok_dir, verify_checksums=True)

    seed_everything(42, deterministic=True)
    cfg = get_preset_config("tiny-cpu", vocab_size=tok.vocab_size)
    model = LumoProForCausalLM(cfg)
    tcfg = TrainingConfig(max_steps=4, warmup_steps=1, allow_cpu_training=True)
    opt = build_adamw_optimizer(model, tcfg, torch.device("cpu"))
    sched = create_warmup_cosine_scheduler(opt, warmup_steps=1, total_steps=4, min_lr_ratio=0.1)

    mgr = LumoCheckpointManager(tmp_path / "ckpts")
    mgr.save_checkpoint(
        model=model,
        optimizer=opt,
        scheduler=sched,
        global_step=2,
        epoch=0,
        best_val_loss=4.0,
        is_best=True,
        metadata={"tokenizer_version": tok.tokenizer_version, "tokenizer_sha256": tok.master_sha256},
    )
    export_dir = mgr.export_inference_checkpoint("best", tmp_path / "export", tokenizer_dir=tok_dir)

    # Hard-disable all outbound socket connections
    def _forbid_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Unexpected outbound network call during LUMO Pro local inference!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    engine = LumoInferenceEngine(
        LumoInferenceConfig(checkpoint_path=str(export_dir), device="cpu", dtype="float32")
    )
    engine.load_model()
    res = engine.generate(
        prompt="Offline check",
        generation_config=GenerationConfig(max_new_tokens=6, temperature=0.0),
    )
    assert res.completion_tokens <= 6
    engine.unload_model()


def test_missing_model_returns_honest_error(tmp_path: Path) -> None:
    engine = LumoInferenceEngine(LumoInferenceConfig(checkpoint_path=str(tmp_path / "missing_ckpt")))
    with pytest.raises(InferenceError) as exc_info:
        engine.load_model()
    assert exc_info.value.status_code == InferenceStatusCode.MODEL_CHECKPOINT_NOT_FOUND


def test_unauthorized_training_and_resource_abuse_are_blocked() -> None:
    valid_token = "lumo_train_auth_9f8e7d6c5b4a3210"
    limits = TrainingResourceLimits(
        max_steps=1000,
        max_batch_size=16,
        max_seq_len=1024,
        max_parameters=100_000_000,
    )

    # 1. Disabled environment blocks even admin
    req_admin = TrainingJobRequest(
        actor_id="prince",
        actor_role="owner",
        auth_token=valid_token,
        requested_steps=100,
        requested_batch_size=4,
        requested_seq_len=256,
        requested_parameters=52_179_456,
    )
    with pytest.raises(SecurityViolationError, match="TRAINING_DISABLED"):
        authorize_training_job(
            req_admin, training_enabled=False, expected_auth_token=valid_token, limits=limits
        )

    # 2. Non-admin user blocked
    req_user = TrainingJobRequest(
        actor_id="untrusted-user",
        actor_role="user",
        auth_token=valid_token,
        requested_steps=10,
        requested_batch_size=2,
        requested_seq_len=64,
        requested_parameters=918_144,
    )
    with pytest.raises(SecurityViolationError, match="UNAUTHORIZED_TRAINING"):
        authorize_training_job(
            req_user, training_enabled=True, expected_auth_token=valid_token, limits=limits
        )

    # 3. Wrong auth token blocked
    req_bad_tok = TrainingJobRequest(
        actor_id="prince",
        actor_role="owner",
        auth_token="wrong-token-000000",
        requested_steps=10,
        requested_batch_size=2,
        requested_seq_len=64,
        requested_parameters=918_144,
    )
    with pytest.raises(SecurityViolationError, match="Invalid training authorization token"):
        authorize_training_job(
            req_bad_tok, training_enabled=True, expected_auth_token=valid_token, limits=limits
        )

    # 4. Runaway resource request blocked
    req_huge = TrainingJobRequest(
        actor_id="prince",
        actor_role="owner",
        auth_token=valid_token,
        requested_steps=999_999,
        requested_batch_size=4,
        requested_seq_len=256,
        requested_parameters=52_179_456,
    )
    with pytest.raises(SecurityViolationError, match="RESOURCE_LIMIT_EXCEEDED"):
        authorize_training_job(
            req_huge, training_enabled=True, expected_auth_token=valid_token, limits=limits
        )

    # 5. Legitimate authorized owner within limits succeeds
    approved = authorize_training_job(
        req_admin, training_enabled=True, expected_auth_token=valid_token, limits=limits
    )
    assert approved["authorized"] is True


def test_unsafe_paths_symlinks_and_uploads_are_rejected(tmp_path: Path) -> None:
    safe_root = tmp_path / "workspace"
    safe_root.mkdir()
    (safe_root / "notes.txt").write_text("ok", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("sensitive", encoding="utf-8")

    # Normal relative path allowed
    assert resolve_safe_path(safe_root, "notes.txt") == (safe_root / "notes.txt").resolve()

    # Traversal, null bytes, and private training directories blocked
    with pytest.raises(SecurityViolationError, match="Path traversal"):
        resolve_safe_path(safe_root, "../secret.txt")
    with pytest.raises(SecurityViolationError, match="Null byte"):
        resolve_safe_path(safe_root, "notes.txt\x00.jpg")
    with pytest.raises(SecurityViolationError, match="private training"):
        resolve_safe_path(safe_root, "raw/private.jsonl", block_private_training_dirs=True)

    # Symlink escape blocked
    link_path = safe_root / "escape_link.txt"
    link_path.symlink_to(outside)
    with pytest.raises(SecurityViolationError, match="Symlink"):
        resolve_safe_path(safe_root, "escape_link.txt", allow_symlinks=False)

    # Executable / Python / Pickle uploads rejected
    for bad_name in ("exploit.py", "weights.pkl", "payload.sh", "../evil.txt", "xss.svg"):
        with pytest.raises(SecurityViolationError):
            validate_upload_metadata(bad_name, size_bytes=128)

    # Oversized upload rejected
    with pytest.raises(SecurityViolationError, match="exceeds maximum limit"):
        validate_upload_metadata("doc.txt", size_bytes=20 * 1024 * 1024, max_size_bytes=1024)

    assert validate_upload_metadata("lesson.md", size_bytes=256) == "lesson.md"


def test_secrets_never_appear_in_logs_or_audit_trails(tmp_path: Path) -> None:
    fake_api_key = "gsk_1234567890abcdefghijklmnop"
    fake_db_url = "postgresql+asyncpg://lumo_admin:SuperSecretPass99@localhost:5432/lumo"
    fake_bearer = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.signature12345"

    scrubbed = redact_secrets_from_text(
        f"Failed with {fake_api_key}, db={fake_db_url}, auth={fake_bearer}"
    )
    assert fake_api_key not in scrubbed
    assert "SuperSecretPass99" not in scrubbed
    assert "signature12345" not in scrubbed

    # Verify logging filter scrubs live log output
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    test_logger = logging.getLogger("lumo.test.secret_redaction")
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False
    test_logger.handlers = [handler]
    test_logger.filters = [SecretRedactingLogFilter(extra_secrets=["custom_secret_xyz987"])]

    test_logger.info("Connecting using %s and custom_secret_xyz987", fake_api_key)
    logged_output = stream.getvalue()
    assert fake_api_key not in logged_output
    assert "custom_secret_xyz987" not in logged_output
    assert "[REDACTED" in logged_output

    # Verify AuditLogger & TelemetryMonitor
    audit_file = tmp_path / "audit.jsonl"
    audit = LumoAuditLogger(audit_file)
    audit.record(
        event_type="auth",
        actor_id="prince",
        action="load_model",
        outcome="denied",
        resource=fake_db_url,
        detail=f"Rejected token {fake_api_key}",
    )
    written = audit_file.read_text(encoding="utf-8")
    assert fake_api_key not in written
    assert "SuperSecretPass99" not in written

    mon = InferenceTelemetryMonitor()
    mon.record_request(status_code="MODEL_READY", latency_ms=120.0, ttft_ms=35.0, prompt_tokens=12, completion_tokens=20)
    mon.record_request(status_code="MODEL_NOT_TRAINED", latency_ms=5.0)
    snap = mon.snapshot()
    assert snap["total_requests"] == 2
    assert snap["error_or_unavailable_requests"] == 1
    assert snap["total_completion_tokens"] == 20


def test_production_env_validation_enforces_hygiene() -> None:
    bad_prod = validate_production_env(
        {
            "ENVIRONMENT": "production",
            "JWT_SECRET_KEY": "short",
            "CSRF_SECRET_KEY": "",
            "COOKIE_SECURE": "false",
            "GROQ_API_KEY": "gsk_leaked_key_in_prod_env_12345",
            "LUMO_EMBEDDING_URL": "https://api.openai.com/v1",
        }
    )
    assert bad_prod.valid is False
    assert len(bad_prod.errors) >= 5

    good_prod = validate_production_env(
        {
            "ENVIRONMENT": "production",
            "JWT_SECRET_KEY": "a" * 64,
            "CSRF_SECRET_KEY": "b" * 64,
            "COOKIE_SECURE": "true",
            "LUMO_PRO_VERIFY_CHECKSUMS": "true",
            "LUMO_PRO_REQUIRE_TRAINED": "true",
            "LUMO_TRAINING_ENABLED": "false",
        }
    )
    assert good_prod.valid is True
    assert good_prod.errors == []
