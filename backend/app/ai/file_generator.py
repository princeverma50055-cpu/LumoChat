from __future__ import annotations

import base64
from collections import OrderedDict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import html as html_lib
import io
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
import zipfile

SUPPORTED_FORMATS: Dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "csv": "text/csv; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "yaml": "application/x-yaml; charset=utf-8",
    "xml": "application/xml; charset=utf-8",
    "sql": "application/sql; charset=utf-8",
    "py": "text/x-python; charset=utf-8",
    "js": "text/javascript; charset=utf-8",
    "ts": "text/typescript; charset=utf-8",
    "css": "text/css; charset=utf-8",
    "sh": "application/x-sh; charset=utf-8",
    "zip": "application/zip",
}

FORMAT_ALIASES: Dict[str, str] = {
    "word": "docx", "doc": "docx", "document": "docx",
    "excel": "xlsx", "xls": "xlsx", "spreadsheet": "xlsx", "sheet": "xlsx",
    "ppt": "pptx", "powerpoint": "pptx", "slides": "pptx", "presentation": "pptx",
    "text": "txt", "markdown": "md", "webpage": "html",
    "python": "py", "javascript": "js", "typescript": "ts",
    "bash": "sh", "shell": "sh", "yml": "yaml", "archive": "zip",
}

MAX_INLINE_DATA_URL_BYTES = 2_400_000


def normalize_format(raw: Optional[str]) -> str:
    val = (raw or "pdf").strip().lower().lstrip(".")
    val = FORMAT_ALIASES.get(val, val)
    return val if val in SUPPORTED_FORMATS else "pdf"


def sanitize_filename(title: str, ext: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (title or "lumo_document").strip()).strip("_")[:48] or "lumo_document"
    return f"{slug}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.{ext}"


def _ascii_safe(text: str) -> str:
    for k, v in {
        "\u2014": "--", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "*", "\u2026": "...", "\u20b9": "Rs.",
    }.items():
        text = text.replace(k, v)
    return text


def _extract_markdown_tables(md: str) -> List[Tuple[List[str], List[List[str]]]]:
    lines, tables, i = md.splitlines(), [], 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:\-]+\|[\s|:\-]+\s*$", lines[i + 1]):
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows: List[List[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                while len(row) < len(headers):
                    row.append("")
                rows.append(row[: len(headers)])
                i += 1
            if headers and rows:
                tables.append((headers, rows))
            continue
        i += 1
    return tables


def _extract_fenced_blocks(md: str) -> List[Tuple[str, str]]:
    return [
        (m.group(1).strip().lower() or "txt", m.group(2).strip())
        for m in re.finditer(r"```([a-zA-Z0-9_+\-]*)\r?\n([\s\S]*?)```", md)
    ]


def _md_inline_to_rl_xml(text: str) -> str:
    esc = html_lib.escape(_ascii_safe(text))
    esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
    esc = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", esc)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", esc)


def _find_unicode_font() -> Optional[str]:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.isfile(path):
            return path
    return None


@dataclass
class StoredFileRecord:
    file_id: str
    filename: str
    fmt: str
    mime_type: str
    raw_bytes: bytes
    created_at: float


class UniversalFileGenerator:
    def __init__(self, max_cached_files: int = 80, ttl_seconds: int = 7200) -> None:
        self._store: OrderedDict[str, StoredFileRecord] = OrderedDict()
        self._max_cached = max_cached_files
        self._ttl_seconds = ttl_seconds

    def _evict_expired(self) -> None:
        now = time.time()
        for k in [k for k, v in self._store.items() if (now - v.created_at) > self._ttl_seconds]:
            self._store.pop(k, None)
        while len(self._store) > self._max_cached:
            self._store.popitem(last=False)

    def get_file(self, file_id: str) -> Optional[StoredFileRecord]:
        self._evict_expired()
        return self._store.get(file_id)

    def list_capabilities(self) -> Dict[str, Any]:
        import importlib.util
        return {
            "ready": True,
            "supported_formats": sorted(SUPPORTED_FORMATS.keys()),
            "engines": {
                "pdf_reportlab": importlib.util.find_spec("reportlab") is not None,
                "docx_python_docx": importlib.util.find_spec("docx") is not None,
                "xlsx_openpyxl": importlib.util.find_spec("openpyxl") is not None,
                "pptx_python_pptx": importlib.util.find_spec("pptx") is not None,
            },
            "cached_files": len(self._store),
        }

    def build_file(
        self, title: str, content: str, fmt: str, sources: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        clean_fmt = normalize_format(fmt)
        clean_title = (title or "LUMO AI Document").strip()[:120]
        filename = sanitize_filename(clean_title, clean_fmt)
        mime_type = SUPPORTED_FORMATS[clean_fmt]
        src_list = sources or []

        if clean_fmt == "pdf":
            raw_bytes = self._build_pdf(clean_title, content, src_list)
        elif clean_fmt == "docx":
            raw_bytes = self._build_docx(clean_title, content, src_list)
        elif clean_fmt == "xlsx":
            raw_bytes = self._build_xlsx(clean_title, content, src_list)
        elif clean_fmt == "pptx":
            raw_bytes = self._build_pptx(clean_title, content, src_list)
        elif clean_fmt == "csv":
            raw_bytes = self._build_csv(content)
        elif clean_fmt == "html":
            raw_bytes = self._build_html(clean_title, content, src_list)
        elif clean_fmt == "json":
            raw_bytes = self._build_json(clean_title, content, src_list)
        elif clean_fmt == "zip":
            raw_bytes = self._build_zip(clean_title, content, src_list)
        elif clean_fmt in ("py", "js", "ts", "css", "sql", "sh", "yaml", "xml"):
            blocks = _extract_fenced_blocks(content)
            raw_bytes = ((blocks[0][1] if blocks else content.strip()) + "\n").encode("utf-8")
        elif clean_fmt == "txt":
            plain = re.sub(r"[#*_`]+", "", content).strip()
            if src_list:
                plain += "\n\nSOURCES:\n" + "\n".join(f"- {s.get('title', 'Source')}: {s.get('url', '')}" for s in src_list)
            raw_bytes = f"{clean_title}\n{'=' * len(clean_title)}\n\n{plain}\n".encode("utf-8")
        else:
            md_body = content.strip()
            if src_list and src_list[0].get("url", "") not in md_body:
                md_body += "\n\n## Verified Sources\n" + "\n".join(f"- [{s.get('title', 'Source')}]({s.get('url', '')})" for s in src_list)
            raw_bytes = (md_body + "\n").encode("utf-8")

        file_id = f"lumo-file-{uuid.uuid4().hex[:12]}"
        self._evict_expired()
        self._store[file_id] = StoredFileRecord(file_id, filename, clean_fmt, mime_type, raw_bytes, time.time())
        size_bytes = len(raw_bytes)
        data_url = (
            f"data:{mime_type.split(';')[0]};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
            if size_bytes <= MAX_INLINE_DATA_URL_BYTES
            else None
        )
        return {
            "file_id": file_id, "filename": filename, "format": clean_fmt, "mime_type": mime_type,
            "size_bytes": size_bytes, "size_kb": round(size_bytes / 1024.0, 1),
            "download_url": f"/api/lumo/files?id={file_id}", "data_url": data_url,
            "sources_count": len(src_list), "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def _build_pdf(self, title: str, content: str, sources: List[Dict[str, str]]) -> bytes:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import HRFlowable, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
            topMargin=18 * mm, bottomMargin=18 * mm, title=_ascii_safe(title), author="LUMO AI",
        )
        base_font, bold_font = "Helvetica", "Helvetica-Bold"
        ttf = _find_unicode_font()
        if ttf:
            try:
                pdfmetrics.registerFont(TTFont("LumoSans", ttf))
                base_font = bold_font = "LumoSans"
            except Exception:
                pass

        styles = getSampleStyleSheet()
        title_st = ParagraphStyle("LumoTitle", parent=styles["Title"], fontName=bold_font, fontSize=20, leading=25, textColor=colors.HexColor("#0F172A"), alignment=0, spaceAfter=4)
        meta_st = ParagraphStyle("LumoMeta", parent=styles["Normal"], fontName=base_font, fontSize=9, leading=12, textColor=colors.HexColor("#475569"), spaceAfter=10)
        h1_st = ParagraphStyle("LumoH1", parent=styles["Heading1"], fontName=bold_font, fontSize=15, leading=20, textColor=colors.HexColor("#1D4ED8"), spaceBefore=12, spaceAfter=5)
        h2_st = ParagraphStyle("LumoH2", parent=styles["Heading2"], fontName=bold_font, fontSize=12.5, leading=16, textColor=colors.HexColor("#0F172A"), spaceBefore=10, spaceAfter=4)
        body_st = ParagraphStyle("LumoBody", parent=styles["Normal"], fontName=base_font, fontSize=10.2, leading=15, textColor=colors.HexColor("#1E293B"), spaceAfter=5)
        bullet_st = ParagraphStyle("LumoBullet", parent=body_st, leftIndent=14, bulletIndent=4, spaceAfter=3.5)
        code_st = ParagraphStyle("LumoCode", parent=styles["Code"], fontName="Courier", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#E2E8F0"), backColor=colors.HexColor("#0F172A"), leftIndent=6, rightIndent=6, spaceBefore=6, spaceAfter=8)

        def safe_para(raw_txt: str, st: ParagraphStyle, bullet: Optional[str] = None) -> Paragraph:
            try:
                return Paragraph(_md_inline_to_rl_xml(raw_txt), st, bulletText=bullet)
            except Exception:
                return Paragraph(html_lib.escape(_ascii_safe(raw_txt)), st, bulletText=bullet)

        story: List[Any] = [
            safe_para(title, title_st),
            safe_para(f"Generated by LUMO AI  |  {datetime.now(timezone.utc).strftime('%d %b %Y, %H:%M UTC')}" + (f"  |  {len(sources)} Verified Sources" if sources else ""), meta_st),
            HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2563EB"), spaceAfter=10),
        ]

        lines, i = content.splitlines(), 0
        while i < len(lines):
            st_line = lines[i].strip()
            if st_line.startswith("```"):
                i += 1
                code_lines: List[str] = []
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    code_lines.append(_ascii_safe(lines[i]))
                    i += 1
                i += 1
                story.append(Preformatted("\n".join(code_lines[:120]), code_st))
                continue
            if st_line.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:\-]+\|[\s|:\-]+\s*$", lines[i + 1]):
                headers = [c.strip() for c in st_line.strip("|").split("|")]
                i += 2
                tbl_data: List[List[Any]] = [[safe_para(f"**{h}**", body_st) for h in headers]]
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    while len(cells) < len(headers):
                        cells.append("")
                    tbl_data.append([safe_para(c, body_st) for c in cells[: len(headers)]])
                    i += 1
                col_w = (A4[0] - 36 * mm) / max(1, len(headers))
                t = Table(tbl_data, colWidths=[col_w] * len(headers), repeatRows=1)
                t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
                story.extend([Spacer(1, 4), t, Spacer(1, 8)])
                continue
            if st_line.startswith("### "):
                story.append(safe_para(st_line[4:], h2_st))
            elif st_line.startswith("## "):
                story.append(safe_para(st_line[3:], h1_st))
            elif st_line.startswith("# "):
                story.append(safe_para(st_line[2:], h1_st))
            elif st_line in ("---", "***"):
                story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1"), spaceBefore=6, spaceAfter=6))
            elif re.match(r"^[-*•]\s+", st_line):
                story.append(safe_para(re.sub(r"^[-*•]\s+", "", st_line), bullet_st, bullet="•"))
            elif re.match(r"^\d+\.\s+", st_line):
                m_num = re.match(r"^(\d+\.)\s+(.*)", st_line)
                if m_num:
                    story.append(safe_para(m_num.group(2), bullet_st, bullet=m_num.group(1)))
            elif st_line:
                story.append(safe_para(st_line, body_st))
            i += 1

        if sources:
            story.extend([Spacer(1, 8), safe_para("Verified References", h1_st)])
            for idx, s in enumerate(sources, 1):
                story.append(safe_para(f"**{s.get('title', 'Source')}** -- {s.get('url', '')}", bullet_st, bullet=f"[{idx}]"))

        def _footer(canvas: Any, doc_obj: Any) -> None:
            canvas.saveState()
            canvas.setFont(base_font, 8)
            canvas.setFillColor(colors.HexColor("#64748B"))
            canvas.drawString(18 * mm, 10 * mm, "LUMO AI Document Studio")
            canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc_obj.page}")
            canvas.restoreState()

        doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
        return buf.getvalue()

    def _build_docx(self, title: str, content: str, sources: List[Dict[str, str]]) -> bytes:
        from docx import Document
        from docx.shared import Pt, RGBColor

        doc = Document()
        h = doc.add_heading(title, level=0)
        if h.runs:
            h.runs[0].font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
        meta = doc.add_paragraph(f"Generated by LUMO AI · {datetime.now(timezone.utc).strftime('%d %b %Y, %H:%M UTC')}")
        if meta.runs:
            meta.runs[0].font.size = Pt(9.5)
            meta.runs[0].font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        lines, i = content.splitlines(), 0
        while i < len(lines):
            st = lines[i].strip()
            if st.startswith("```"):
                i += 1
                cb: List[str] = []
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    cb.append(lines[i])
                    i += 1
                i += 1
                p = doc.add_paragraph("\n".join(cb))
                if p.runs:
                    p.runs[0].font.name, p.runs[0].font.size = "Courier New", Pt(9)
                continue
            if st.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:\-]+\|[\s|:\-]+\s*$", lines[i + 1]):
                headers = [c.strip() for c in st.strip("|").split("|")]
                i += 2
                rows: List[List[str]] = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    while len(cells) < len(headers):
                        cells.append("")
                    rows.append(cells[: len(headers)])
                    i += 1
                tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
                tbl.style = "Table Grid"
                for ci, hv in enumerate(headers):
                    tbl.rows[0].cells[ci].text = hv
                for ri, rv in enumerate(rows, 1):
                    for ci, cv in enumerate(rv):
                        tbl.rows[ri].cells[ci].text = cv
                continue
            if st.startswith("### "):
                doc.add_heading(st[4:], level=3)
            elif st.startswith("## "):
                doc.add_heading(st[3:], level=2)
            elif st.startswith("# "):
                doc.add_heading(st[2:], level=1)
            elif re.match(r"^[-*•]\s+", st):
                doc.add_paragraph(re.sub(r"^[-*•]\s+", "", st), style="List Bullet")
            elif re.match(r"^\d+\.\s+", st):
                doc.add_paragraph(re.sub(r"^\d+\.\s+", "", st), style="List Number")
            elif st and st not in ("---", "***"):
                doc.add_paragraph(re.sub(r"\*\*(.+?)\*\*", r"\1", st))
            i += 1

        if sources:
            doc.add_heading("Verified Sources", level=2)
            for s in sources:
                doc.add_paragraph(f"{s.get('title', 'Source')} -- {s.get('url', '')}", style="List Bullet")
        out = io.BytesIO()
        doc.save(out)
        return out.getvalue()

    def _build_xlsx(self, title: str, content: str, sources: List[Dict[str, str]]) -> bytes:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter

        wb = Workbook()
        tables = _extract_markdown_tables(content)
        h_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        z_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
        h_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        b_font = Font(name="Calibri", size=10.5, color="0F172A")
        thin = Side(border_style="thin", color="CBD5E1")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        def style_sheet(ws: Any, headers: List[str], rows: List[List[str]]) -> None:
            ws.append(headers)
            for ci in range(1, len(headers) + 1):
                c = ws.cell(row=1, column=ci)
                c.fill, c.font, c.border = h_fill, h_font, border
                c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            for ri, row in enumerate(rows, start=2):
                parsed = [
                    (float(v.replace(",", "").strip()) if "." in v else int(v.replace(",", "").strip()))
                    if re.fullmatch(r"-?\d+(?:\.\d+)?", v.replace(",", "").strip()) else v
                    for v in row
                ]
                ws.append(parsed)
                for ci in range(1, len(headers) + 1):
                    c = ws.cell(row=ri, column=ci)
                    c.font, c.border = b_font, border
                    c.alignment = Alignment(vertical="top", wrap_text=True)
                    if ri % 2 == 1:
                        c.fill = z_fill
            ws.freeze_panes = "A2"
            for ci in range(1, len(headers) + 1):
                max_len = max(len(str(ws.cell(row=r, column=ci).value or "")) for r in range(1, min(ws.max_row, 80) + 1))
                ws.column_dimensions[get_column_letter(ci)].width = min(48, max(14, max_len + 4))

        if tables:
            for idx, (headers, rows) in enumerate(tables):
                ws = wb.active if idx == 0 else wb.create_sheet(title=f"Table_{idx + 1}")
                if idx == 0:
                    ws.title = "Data"
                style_sheet(ws, headers, rows)
        else:
            ws = wb.active
            ws.title = "Report"
            rows, sec = [], "Overview"
            for line in content.splitlines():
                st = line.strip()
                if not st:
                    continue
                if st.startswith("#"):
                    sec = st.lstrip("# ").strip()
                else:
                    rows.append([sec, re.sub(r"^[-*•]\s+", "", st)])
            style_sheet(ws, ["Section", "Details"], rows or [["Title", title]])

        if sources:
            sws = wb.create_sheet(title="Sources")
            style_sheet(sws, ["#", "Title", "URL"], [[str(i), s.get("title", ""), s.get("url", "")] for i, s in enumerate(sources, 1)])
        out = io.BytesIO()
        wb.save(out)
        return out.getvalue()

    def _build_pptx(self, title: str, content: str, sources: List[Dict[str, str]]) -> bytes:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.util import Inches, Pt

        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
        blank = prs.slide_layouts[6]

        cover = prs.slides.add_slide(blank)
        cover.background.fill.solid()
        cover.background.fill.fore_color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        tf = cover.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.3), Inches(2.2)).text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text, p.font.size, p.font.bold, p.font.color.rgb = title, Pt(40), True, RGBColor(0xF8, 0xFA, 0xFC)
        sub = tf.add_paragraph()
        sub.text, sub.font.size, sub.font.color.rgb = f"Prepared by LUMO AI · {datetime.now(timezone.utc).strftime('%d %b %Y')}", Pt(18), RGBColor(0x38, 0xBD, 0xF8)

        sections: List[Tuple[str, List[str]]] = []
        cur_h, cur_b = "Key Insights", []
        for raw in content.splitlines():
            st = raw.strip()
            if not st or st.startswith("```"):
                continue
            if st.startswith("#"):
                if cur_b:
                    sections.append((cur_h, cur_b))
                    cur_b = []
                cur_h = st.lstrip("# ").strip()[:80]
            else:
                cb = re.sub(r"^[-*•\d.)]+\s*", "", re.sub(r"\*\*(.+?)\*\*", r"\1", st))
                if cb:
                    cur_b.append(cb[:220])
        if cur_b:
            sections.append((cur_h, cur_b))
        if sources:
            sections.append(("Verified Sources", [f"{s.get('title', 'Source')} ({s.get('url', '')})" for s in sources[:8]]))

        for heading, bullets in sections[:18]:
            for cs in range(0, len(bullets), 6):
                slide = prs.slides.add_slide(blank)
                slide.background.fill.solid()
                slide.background.fill.fore_color.rgb = RGBColor(0xF8, 0xFA, 0xFC)
                hp = slide.shapes.add_textbox(Inches(0.8), Inches(0.55), Inches(11.7), Inches(0.9)).text_frame.paragraphs[0]
                hp.text, hp.font.size, hp.font.bold, hp.font.color.rgb = (heading if cs == 0 else f"{heading} (Cont.)"), Pt(28), True, RGBColor(0x1E, 0x3A, 0x8A)
                btf = slide.shapes.add_textbox(Inches(0.9), Inches(1.65), Inches(11.5), Inches(5.2)).text_frame
                btf.word_wrap = True
                for bi, item in enumerate(bullets[cs : cs + 6]):
                    bp = btf.paragraphs[0] if bi == 0 else btf.add_paragraph()
                    bp.text, bp.font.size, bp.font.color.rgb, bp.space_after = f"•  {item}", Pt(18), RGBColor(0x1E, 0x29, 0x3B), Pt(12)

        out = io.BytesIO()
        prs.save(out)
        return out.getvalue()

    def _build_csv(self, content: str) -> bytes:
        tables = _extract_markdown_tables(content)
        sio = io.StringIO()
        w = csv.writer(sio)
        if tables:
            w.writerow(tables[0][0])
            w.writerows(tables[0][1])
        else:
            for lang, blk in _extract_fenced_blocks(content):
                if lang == "csv":
                    return (blk + "\n").encode("utf-8")
            w.writerow(["Item", "Detail"])
            for idx, ln in enumerate([x.strip() for x in content.splitlines() if x.strip()], 1):
                w.writerow([idx, re.sub(r"^[#\-*•\s]+", "", ln)])
        return sio.getvalue().encode("utf-8")

    def _build_html(self, title: str, content: str, sources: List[Dict[str, str]]) -> bytes:
        for lang, blk in _extract_fenced_blocks(content):
            if lang == "html" and ("<html" in blk.lower() or "<!doctype" in blk.lower()):
                return blk.encode("utf-8")
        out_lines = []
        for raw in content.splitlines():
            st = raw.strip()
            if not st:
                continue
            esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html_lib.escape(st))
            if st.startswith("### "):
                out_lines.append(f"<h3>{esc[4:]}</h3>")
            elif st.startswith("## "):
                out_lines.append(f"<h2>{esc[3:]}</h2>")
            elif st.startswith("# "):
                out_lines.append(f"<h1>{esc[2:]}</h1>")
            elif re.match(r"^[-*•]\s+", st):
                out_lines.append(f"<li>{re.sub(r'^[-*•]\s+', '', esc)}</li>")
            else:
                out_lines.append(f"<p>{esc}</p>")
        src_html = (
            "<h2>Verified Sources</h2><ul>" + "".join(
                f'<li><a href="{html_lib.escape(s.get("url", ""))}" target="_blank">{html_lib.escape(s.get("title", "Source"))}</a></li>'
                for s in sources
            ) + "</ul>"
        ) if sources else ""
        return (
            f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'/><meta name='viewport' content='width=device-width,initial-scale=1'/>"
            f"<title>{html_lib.escape(title)}</title><style>body{{font-family:system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 20px;color:#0f172a;line-height:1.68;background:#f8fafc;}}"
            f"h1{{color:#1d4ed8;border-bottom:2px solid #2563eb;padding-bottom:8px;}}a{{color:#2563eb;}}</style></head><body>"
            f"<h1>{html_lib.escape(title)}</h1>" + "\n".join(out_lines) + src_html + "</body></html>"
        ).encode("utf-8")

    def _build_json(self, title: str, content: str, sources: List[Dict[str, str]]) -> bytes:
        for lang, blk in _extract_fenced_blocks(content):
            if lang == "json":
                try:
                    return json.dumps(json.loads(blk), indent=2, ensure_ascii=False).encode("utf-8")
                except Exception:
                    pass
        try:
            return json.dumps(json.loads(content.strip()), indent=2, ensure_ascii=False).encode("utf-8")
        except Exception:
            return json.dumps(
                {"title": title, "generated_by": "LUMO AI", "generated_at": datetime.now(timezone.utc).isoformat(), "content": content.strip(), "sources": sources},
                indent=2, ensure_ascii=False,
            ).encode("utf-8")

    def _build_zip(self, title: str, content: str, sources: List[Dict[str, str]]) -> bytes:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("README.md", f"# {title}\n\n{content.strip()}\n")
            for idx, (lang, blk) in enumerate(_extract_fenced_blocks(content), 1):
                ext = normalize_format(lang) if (lang in SUPPORTED_FORMATS or lang in FORMAT_ALIASES) else "txt"
                zf.writestr(f"file_{idx}.{ext}", blk + "\n")
            if sources:
                zf.writestr("sources.json", json.dumps(sources, indent=2, ensure_ascii=False))
        return out.getvalue()


universal_file_generator = UniversalFileGenerator()
