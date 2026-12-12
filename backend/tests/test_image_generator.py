from __future__ import annotations

from app.ai.image_generator import detect_aspect_ratio, lumo_image_generator


def test_cloudflare_flux_image_generator_config():
    assert detect_aspect_ratio('Create a YouTube thumbnail for AI') == '16:9'
    assert detect_aspect_ratio('Make a 9:16 vertical reel wallpaper') == '9:16'
    assert detect_aspect_ratio('Draw a minimalist logo') == '1:1'
    st = lumo_image_generator.get_readiness()
    assert st['engine'] == 'lumo-image-studio'
    assert st['provider'] == 'cloudflare_workers_ai'
    assert '@cf/black-forest-labs/flux-1-schnell' in [st['primary_model'], *st['fallback_models']]
