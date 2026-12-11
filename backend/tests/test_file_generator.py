from __future__ import annotations

from app.ai.file_generator import universal_file_generator


def test_universal_file_generator_all_formats():
    sample_md = (
        "# Today AI News Report\n\n"
        "## Executive Summary\n"
        "- India AI compute infrastructure expanded rapidly in 2026.\n"
        "- Open-weight models improved reasoning latency by 40%.\n\n"
        "## Comparison Table\n"
        "| Metric | Value | Trend |\n"
        "| --- | --- | --- |\n"
        "| Latency | 120ms | Down |\n"
        "| Accuracy | 94.5% | Up |\n\n"
        "```python\nprint('Hello LUMO')\n```\n"
    )
    sources = [{"title": "LUMO Research", "url": "https://projectxhub.in"}]
    pdf = universal_file_generator.build_file("Today News", sample_md, "pdf", sources)
    rec_pdf = universal_file_generator.get_file(pdf["file_id"])
    assert rec_pdf is not None and rec_pdf.raw_bytes.startswith(b"%PDF-")
    for fmt in ("docx", "xlsx", "pptx", "zip"):
        art = universal_file_generator.build_file("Test Doc", sample_md, fmt, sources)
        rec = universal_file_generator.get_file(art["file_id"])
        assert rec is not None and rec.raw_bytes.startswith(b"PK\x03\x04"), f"Invalid {fmt}"
    for fmt in ("csv", "html", "json", "md", "txt", "py"):
        art = universal_file_generator.build_file("Test Text", sample_md, fmt, sources)
        rec = universal_file_generator.get_file(art["file_id"])
        assert rec is not None and len(rec.raw_bytes) > 10
