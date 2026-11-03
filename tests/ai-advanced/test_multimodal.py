from __future__ import annotations

import io
import math
from pathlib import Path
import struct
import sys
import wave


def _load_multimodal_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "multimodal"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import multimodal_router as mr
    import image_ocr as iocr
    return mr, iocr


def _make_valid_png_bytes(width: int = 1344, height: int = 672) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00" * 64


def _make_voiced_wav_bytes(sample_rate: int = 16000, duration_sec: float = 0.4) -> bytes:
    buf = io.BytesIO()
    n_samples = int(sample_rate * duration_sec)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            # 180 Hz voiced sine wave
            val = int(12000 * math.sin(2.0 * math.pi * 180.0 * (i / float(sample_rate))))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def test_multimodal_router_end_to_end_vision_ocr_audio_video():
    mr, iocr = _load_multimodal_pkg()
    router = mr.LumoMultimodalRouter()

    png_bytes = _make_valid_png_bytes(1344, 672)
    wav_bytes = _make_voiced_wav_bytes()
    ocr_boxes = [
        iocr.OCRTextBox("b1", "Invoice Number: INV-9001", 0.05, 0.05, 0.45, 0.12, block_type="heading"),
        iocr.OCRTextBox("b2", "Total Amount: ₹999.00", 0.05, 0.15, 0.45, 0.22, block_type="paragraph"),
        iocr.OCRTextBox("c1", "Plan", 0.05, 0.40, 0.25, 0.48, block_type="table_cell"),
        iocr.OCRTextBox("c2", "Price", 0.30, 0.40, 0.50, 0.48, block_type="table_cell"),
        iocr.OCRTextBox("c3", "LUMO Pro", 0.05, 0.52, 0.25, 0.60, block_type="table_cell"),
        iocr.OCRTextBox("c4", "₹999", 0.30, 0.52, 0.50, 0.60, block_type="table_cell"),
    ]

    req = mr.MultimodalEnvelopeRequest(
        prompt="What is the Total Amount on this invoice?",
        image_bytes_list=[png_bytes],
        ocr_boxes=ocr_boxes,
        audio_wav_bytes=wav_bytes,
        video_frames_bytes=[png_bytes, png_bytes[::-1]],
        video_fps=2.0,
    )
    resp = router.process_multimodal_request(req)

    assert resp.target_model_slug == "lumo-vision-7b"
    assert "₹999.00" in (resp.vqa_answer or "")
    assert resp.document_kv_fields.get("Invoice Number") == "INV-9001"
    assert resp.speaker_emotion in {"calm", "confident_engaged", "stressed_urgent", "hesitant"}
    assert resp.rope_3d_grid_count > 0
    assert abs(sum(resp.modality_attention_weights.values()) - 1.0) < 1e-2

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
