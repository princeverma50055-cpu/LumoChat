import pytest

from app.core.security.rate_limiter import SlidingWindowRateLimiter
from app.repositories.api_key_repo import (
    API_KEY_PREFIX_TAG,
    generate_raw_api_key,
    hash_api_key,
)
from app.schemas.dev_api import OpenAIChatCompletionRequest, OpenAIChatMessage

def test_api_key_generation_and_sha256_hashing():
    raw_key, prefix, key_hash = generate_raw_api_key()
    assert raw_key.startswith(API_KEY_PREFIX_TAG)
    assert len(raw_key) == len(API_KEY_PREFIX_TAG) + 48
    assert prefix == raw_key[:16]
    assert len(key_hash) == 64
    assert hash_api_key(raw_key) == key_hash

def test_sliding_window_rate_limiter_enforcement():
    limiter = SlidingWindowRateLimiter(window_seconds=60.0)
    key_id = "test-key-uuid"

    # Limit of 3 requests per minute at t=100.0
    d1 = limiter.check_and_record(key_id, limit_rpm=3, now=100.0)
    d2 = limiter.check_and_record(key_id, limit_rpm=3, now=110.0)
    d3 = limiter.check_and_record(key_id, limit_rpm=3, now=120.0)
    assert d1.allowed is True and d1.remaining == 2
    assert d2.allowed is True and d2.remaining == 1
    assert d3.allowed is True and d3.remaining == 0

    # 4th request within the 60s window is rejected
    d4 = limiter.check_and_record(key_id, limit_rpm=3, now=130.0)
    assert d4.allowed is False
    assert d4.remaining == 0
    assert d4.reset_after_seconds == 30

    # At t=161.0 (first request at t=100.0 expired), request succeeds again
    d5 = limiter.check_and_record(key_id, limit_rpm=3, now=161.0)
    assert d5.allowed is True
    assert d5.remaining == 0

def test_openai_compatible_request_schema():
    req = OpenAIChatCompletionRequest(
        model="lumo-coder-14b",
        messages=[
            OpenAIChatMessage(role="system", content="You are a coder."),
            OpenAIChatMessage(role="user", content="Write quicksort in Python."),
        ],
        temperature=0.2,
        stream=False,
    )
    assert req.model == "lumo-coder-14b"
    assert len(req.messages) == 2
