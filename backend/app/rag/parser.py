import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

@dataclass
class ParsedDocument:
    title: str
    mime_type: str
    size_bytes: int
    content_hash: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

class MultiFormatDocumentParser:
    MAX_UPLOAD_BYTES = 25 * 1024 * 1024
    SUPPORTED_TEXT_EXTENSIONS = {
        ".md", ".txt", ".py", ".ts", ".tsx", ".js", ".jsx", ".sql", ".yaml", ".yml",
        ".html", ".css", ".sh", ".bash", ".java", ".c", ".cpp", ".go", ".rs", ".php",
        ".rb", ".toml", ".ini", ".xml", ".env.example"
    }

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        base = Path(filename or "document.txt").name
        cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)
        return cleaned[:120] or "document.txt"


    def parse_bytes(
        self, filename: str, raw_bytes: bytes, mime_type: str = "application/octet-stream"
    ) -> ParsedDocument:
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(raw_bytes) > self.MAX_UPLOAD_BYTES:
            raise ValueError(f"File exceeds maximum allowed size of {self.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        filename = self.sanitize_filename(filename)

        size_bytes = len(raw_bytes)
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        ext = Path(filename).suffix.lower()

        if ext == ".pdf" or mime_type == "application/pdf":
            text, meta = self._parse_pdf(raw_bytes)
        elif ext == ".docx" or mime_type in (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ):
            text, meta = self._parse_docx(raw_bytes)
        elif ext == ".json" or mime_type == "application/json":
            text, meta = self._parse_json(raw_bytes)
        elif ext == ".csv" or mime_type == "text/csv":
            text, meta = self._parse_csv(raw_bytes)
        elif ext in self.SUPPORTED_TEXT_EXTENSIONS or mime_type.startswith("text/"):
            text = raw_bytes.decode("utf-8", errors="replace")
            meta = {"format": ext.lstrip(".") or "text", "line_count": len(text.splitlines())}
        else:
            raise ValueError(f"Unsupported file format: {filename} ({mime_type})")

        cleaned_text = self._normalize_whitespace(text)
        if not cleaned_text:
            raise ValueError(f"No extractable text found in document '{filename}'.")

        return ParsedDocument(
            title=filename,
            mime_type=mime_type,
            size_bytes=size_bytes,
            content_hash=content_hash,
            text=cleaned_text,
            metadata=meta,
        )

    def _parse_pdf(self, raw_bytes: bytes) -> tuple[str, Dict[str, Any]]:
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages), {"format": "pdf", "page_count": len(reader.pages)}
        except ImportError:
            # Fallback if pypdf is not installed in minimal test env
            decoded = raw_bytes.decode("latin-1", errors="ignore")
            return decoded, {"format": "pdf_raw_fallback"}

    def _parse_docx(self, raw_bytes: bytes) -> tuple[str, Dict[str, Any]]:
        try:
            import docx
            doc = docx.Document(io.BytesIO(raw_bytes))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs), {"format": "docx", "paragraph_count": len(paragraphs)}
        except ImportError:
            decoded = raw_bytes.decode("utf-8", errors="ignore")
            return decoded, {"format": "docx_raw_fallback"}

    def _parse_json(self, raw_bytes: bytes) -> tuple[str, Dict[str, Any]]:
        obj = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        pretty = json.dumps(obj, indent=2, ensure_ascii=False)
        return pretty, {"format": "json"}

    def _parse_csv(self, raw_bytes: bytes) -> tuple[str, Dict[str, Any]]:
        decoded = raw_bytes.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(decoded))
        rows = [" | ".join(row) for row in reader if any(cell.strip() for cell in row)]
        return "\n".join(rows), {"format": "csv", "row_count": len(rows)}

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
        return "\n".join(lines).strip()

document_parser = MultiFormatDocumentParser()
