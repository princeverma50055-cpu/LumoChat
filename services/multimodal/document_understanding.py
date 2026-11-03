from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

try:  # dual-import-guard
    from .image_ocr import OCRTextBox, SpatialOCREngine
except ImportError:
    from image_ocr import OCRTextBox, SpatialOCREngine


@dataclass
class DocumentSectionNode:
    section_id: str
    heading: str
    level: int
    content_blocks: List[str] = field(default_factory=list)


@dataclass
class DocumentUnderstandingReport:
    document_type: str  # "invoice_receipt", "technical_spec", "research_paper", "general_document"
    extracted_key_values: Dict[str, str]
    reconstructed_markdown_tables: List[str]
    section_hierarchy: List[DocumentSectionNode]
    full_structured_markdown: str
    reading_order_confidence: float


class DocumentUnderstandingEngine:
    """
    Layout-aware document intelligence engine extracting Key-Value form fields,
    assembling 2D spatial table cells into Markdown tables, and building section trees.
    """

    KV_PAIR_REGEX = re.compile(
        r"^\s*([A-Za-z][A-Za-z0-9\s_\-/]{1,35}?)\s*[:\-]\s*([^\n]{1,120})\s*$"
    )

    def __init__(self, ocr_engine: SpatialOCREngine | None = None) -> None:
        self.ocr_engine = ocr_engine or SpatialOCREngine()

    def analyze_document_layout(
        self, boxes: List[OCRTextBox]
    ) -> DocumentUnderstandingReport:
        non_table_boxes = [b for b in boxes if b.block_type != "table_cell"]
        table_cell_boxes = [b for b in boxes if b.block_type == "table_cell"]

        ocr_res = self.ocr_engine.process_ocr_boxes(non_table_boxes)

        kv_pairs = self._extract_key_value_fields(ocr_res.ordered_text)
        md_tables = (
            [self.assemble_markdown_table_from_cells(table_cell_boxes)]
            if table_cell_boxes
            else []
        )
        sections = self._build_section_hierarchy(non_table_boxes)
        doc_type = self._classify_document_type(ocr_res.ordered_text, kv_pairs)

        full_md_parts = [ocr_res.markdown_representation]
        if md_tables:
            full_md_parts.extend(md_tables)

        return DocumentUnderstandingReport(
            document_type=doc_type,
            extracted_key_values=kv_pairs,
            reconstructed_markdown_tables=md_tables,
            section_hierarchy=sections,
            full_structured_markdown="\n\n".join(p for p in full_md_parts if p).strip(),
            reading_order_confidence=ocr_res.mean_confidence,
        )

    def assemble_markdown_table_from_cells(self, cell_boxes: List[OCRTextBox]) -> str:
        """Clusters 2D spatial `table_cell` bounding boxes into rows and columns."""
        if not cell_boxes:
            return ""

        by_y = sorted(cell_boxes, key=lambda b: b.y_center)
        rows: List[List[OCRTextBox]] = []

        for cell in by_y:
            if not rows or abs(cell.y_center - rows[-1][0].y_center) > 0.6 * max(cell.height, rows[-1][0].height):
                rows.append([cell])
            else:
                rows[-1].append(cell)

        for r in rows:
            r.sort(key=lambda b: b.x_min)

        num_cols = max(len(r) for r in rows)
        md_rows: List[str] = []

        for r_idx, r in enumerate(rows):
            padded_texts = [c.text.replace("|", "\\|") for c in r] + [""] * (num_cols - len(r))
            md_rows.append("| " + " | ".join(padded_texts) + " |")
            if r_idx == 0:
                md_rows.append("|" + "|".join(["---"] * num_cols) + "|")

        return "\n".join(md_rows)

    def _extract_key_value_fields(self, ordered_text: str) -> Dict[str, str]:
        kv: Dict[str, str] = {}
        for line in ordered_text.splitlines():
            match = self.KV_PAIR_REGEX.match(line.strip())
            if match:
                k = match.group(1).strip()
                v = match.group(2).strip()
                if len(k.split()) <= 5:
                    kv[k] = v
        return kv

    def _build_section_hierarchy(
        self, boxes: List[OCRTextBox]
    ) -> List[DocumentSectionNode]:
        ordered = self.ocr_engine.process_ocr_boxes(boxes)
        box_map = {b.box_id: b for b in boxes}

        sections: List[DocumentSectionNode] = []
        current_sec = DocumentSectionNode(
            section_id="sec_0", heading="Document Preamble", level=1
        )

        for bid in ordered.reading_order_box_ids:
            b = box_map[bid]
            if b.block_type == "heading":
                if current_sec.content_blocks or current_sec.section_id != "sec_0":
                    sections.append(current_sec)
                current_sec = DocumentSectionNode(
                    section_id=f"sec_{len(sections) + 1}",
                    heading=b.text,
                    level=2,
                )
            else:
                current_sec.content_blocks.append(b.text)

        sections.append(current_sec)
        return sections

    @staticmethod
    def _classify_document_type(text: str, kv_pairs: Dict[str, str]) -> str:
        low = text.lower()
        if any(k in low for k in ("invoice", "gstin", "razorpay", "receipt", "amount paid", "₹")):
            return "invoice_receipt"
        if any(k in low for k in ("abstract", "references", "theorem", "methodology")):
            return "research_paper"
        if any(k in low for k in ("architecture", "endpoint", "dockerfile", "schema")) or len(kv_pairs) >= 3:
            return "technical_spec"
        return "general_document"
