from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class OCRTextBox:
    box_id: str
    text: str
    x_min: float  # Normalized [0.0, 1.0] or pixel coordinates
    y_min: float
    x_max: float
    y_max: float
    confidence: float = 0.94
    block_type: str = "paragraph"  # "heading", "paragraph", "table_cell", "code"

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    @property
    def height(self) -> float:
        return max(1e-4, self.y_max - self.y_min)


@dataclass
class StructuredOCRResult:
    ordered_text: str
    markdown_representation: str
    reading_order_box_ids: List[str]
    detected_columns: int
    mean_confidence: float
    low_confidence_spans: List[str] = field(default_factory=list)


class SpatialOCREngine:
    """
    Reconstructs multi-column reading order from raw OCR bounding boxes using
    XY-Cut spatial projection profiles and synthesizes structured Markdown.
    """

    OCR_CONFUSION_FIXES: List[Tuple[re.Pattern[str], str]] = [
        (re.compile(r"(?<=\b[0-9])[lI](?=[0-9]\b)"), "1"),
        (re.compile(r"(?<=\b[0-9])O(?=[0-9]\b)"), "0"),
        (re.compile(r"\bdef\s+([a-zA-Z0-9_]+)\s*\("), r"def \1("),
    ]

    def process_ocr_boxes(
        self, boxes: List[OCRTextBox], column_gap_threshold: float = 0.08
    ) -> StructuredOCRResult:
        if not boxes:
            return StructuredOCRResult(
                ordered_text="",
                markdown_representation="",
                reading_order_box_ids=[],
                detected_columns=1,
                mean_confidence=1.0,
            )

        cleaned_boxes = [self._apply_lexical_repair(b) for b in boxes]
        columns = self._partition_columns_xy_cut(cleaned_boxes, column_gap_threshold)

        ordered_boxes: List[OCRTextBox] = []
        for col_group in columns:
            ordered_boxes.extend(self._sort_lines_within_column(col_group))

        plain_lines: List[str] = []
        md_lines: List[str] = []
        low_conf: List[str] = []

        for b in ordered_boxes:
            plain_lines.append(b.text)
            if b.confidence < 0.75:
                low_conf.append(b.text)

            if b.block_type == "heading":
                md_lines.append(f"### {b.text}")
            elif b.block_type == "code":
                md_lines.append(f"```\n{b.text}\n```")
            else:
                md_lines.append(b.text)

        mean_conf = round(
            sum(b.confidence for b in ordered_boxes) / float(len(ordered_boxes)), 4
        )

        return StructuredOCRResult(
            ordered_text="\n".join(plain_lines),
            markdown_representation="\n\n".join(md_lines),
            reading_order_box_ids=[b.box_id for b in ordered_boxes],
            detected_columns=len(columns),
            mean_confidence=mean_conf,
            low_confidence_spans=low_conf,
        )

    def _apply_lexical_repair(self, box: OCRTextBox) -> OCRTextBox:
        repaired = box.text.strip()
        for pattern, repl in self.OCR_CONFUSION_FIXES:
            repaired = pattern.sub(repl, repaired)
        box.text = repaired
        return box

    @staticmethod
    def _partition_columns_xy_cut(
        boxes: List[OCRTextBox], gap_threshold: float
    ) -> List[List[OCRTextBox]]:
        """Partitions boxes into vertical columns if a clean horizontal valley separates them."""
        if len(boxes) <= 1:
            return [list(boxes)]

        sorted_by_x = sorted(boxes, key=lambda b: b.x_min)
        columns: List[List[OCRTextBox]] = [[sorted_by_x[0]]]
        current_col_max_x = sorted_by_x[0].x_max

        for b in sorted_by_x[1:]:
            if (b.x_min - current_col_max_x) >= gap_threshold:
                columns.append([b])
                current_col_max_x = b.x_max
            else:
                columns[-1].append(b)
                current_col_max_x = max(current_col_max_x, b.x_max)

        return columns

    @staticmethod
    def _sort_lines_within_column(col_boxes: List[OCRTextBox]) -> List[OCRTextBox]:
        """Groups boxes into horizontal text lines by vertical overlap and sorts left-to-right."""
        by_y = sorted(col_boxes, key=lambda b: b.y_center)
        lines: List[List[OCRTextBox]] = []

        for box in by_y:
            placed = False
            for line in lines:
                ref = line[0]
                if abs(box.y_center - ref.y_center) <= 0.55 * max(box.height, ref.height):
                    line.append(box)
                    placed = True
                    break
            if not placed:
                lines.append([box])

        flattened: List[OCRTextBox] = []
        for line in lines:
            line.sort(key=lambda b: b.x_min)
            flattened.extend(line)
        return flattened
