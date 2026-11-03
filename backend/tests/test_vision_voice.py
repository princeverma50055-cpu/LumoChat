import base64
import pytest

from app.schemas.vision_voice import VisionAnalyzeRequest, VisionImageInput
from app.services.vision_voice_service import LumoVisionVoiceService

def test_image_magic_bytes_validation():
    # Valid PNG header
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    assert LumoVisionVoiceService.validate_image_bytes(png_bytes) == "image/png"

    # Valid JPEG header
    jpg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"
    assert LumoVisionVoiceService.validate_image_bytes(jpg_bytes) == "image/jpeg"

    # Valid WEBP header
    webp_bytes = b"RIFF\x24\x00\x00\x00WEBPVP8 "
    assert LumoVisionVoiceService.validate_image_bytes(webp_bytes) == "image/webp"

    # Invalid header raises ValueError
    with pytest.raises(ValueError, match="Unsupported or corrupted image header"):
        LumoVisionVoiceService.validate_image_bytes(b"NOT_AN_IMAGE_PAYLOAD_12345")

def test_schema_strips_data_uri_prefix():
    raw_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    b64 = base64.b64encode(raw_png).decode("ascii")
    img_input = VisionImageInput(
        mime_type="image/png",
        image_base64=f"data:image/png;base64,{b64}",
        file_name="diagram.png",
    )
    assert img_input.image_base64 == b64

def test_deterministic_riff_wav_synthesis():
    wav_bytes = LumoVisionVoiceService.generate_deterministic_wav(
        text="LUMO Voice synthesis test.",
        sample_rate=24000,
        voice="lumo-aura",
    )
    # Verify RIFF WAVE header
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    assert len(wav_bytes) > 1000
