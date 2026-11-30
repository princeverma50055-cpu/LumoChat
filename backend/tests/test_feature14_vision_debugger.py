from __future__ import annotations

import base64
import struct
import zlib

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.vision_debugger import (
    VisionScreenshotDebugger,
    classify_error_signatures,
    inspect_image_data_url,
)


def _make_tiny_png(width: int = 320, height: int = 180) -> str:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = struct.pack(">I", 13) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    iend_chunk = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    raw = b"\x89PNG\r\n\x1a\n" + ihdr_chunk + iend_chunk
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def test_inspect_image_data_url_and_signature_classifier() -> None:
    png_url = _make_tiny_png(640, 360)
    meta = inspect_image_data_url(png_url)
    assert meta.width == 640
    assert meta.height == 360
    assert meta.mime_type == "image/png"

    sigs = classify_error_signatures("Error: Hydration failed because initial UI did not match")
    assert any(s["code"] == "NEXT_HYDRATION" for s in sigs)

    with pytest.raises(ValueError):
        inspect_image_data_url("data:text/plain;base64,SGVsbG8=")


@pytest.mark.asyncio
async def test_vision_debugger_honest_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    dbg = VisionScreenshotDebugger()
    dbg.vision_base_url = ""

    events = []
    async for evt in dbg.analyze_stream(_make_tiny_png(), prompt="Fix 422 error"):
        events.append(evt)

    assert events[0]["event"] == "image_inspected"
    assert events[1]["event"] == "error"
    assert events[1]["data"]["code"] == "MODEL_NOT_CONFIGURED"
