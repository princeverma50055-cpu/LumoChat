from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:  # dual-import-guard
    from .document_understanding import DocumentUnderstandingEngine
except ImportError:
    from document_understanding import DocumentUnderstandingEngine
try:  # dual-import-guard
    from .image_ocr import OCRTextBox
except ImportError:
    from image_ocr import OCRTextBox
try:  # dual-import-guard
    from .image_understanding import ImageUnderstandingEngine
except ImportError:
    from image_understanding import ImageUnderstandingEngine


@dataclass
class GroundedVQAResponse:
    question: str
    answer: str
    question_type: str  # "ocr_lookup", "chart_numeric", "spatial_grounding", "holistic_scene"
    grounded_bounding_box: Optional[Tuple[float, float, float, float]]
    supporting_ocr_snippets: List[str] = field(default_factory=list)
    confidence: float = 0.91


class VisualQuestionAnsweringEngine:
    """
    Answers natural-language questions over images, charts, UI screenshots, and diagrams
    with explicit bounding-box coordinate grounding.
    """

    def __init__(
        self,
        image_engine: Optional[ImageUnderstandingEngine] = None,
        doc_engine: Optional[DocumentUnderstandingEngine] = None,
    ) -> None:
        self.image_engine = image_engine or ImageUnderstandingEngine()
        self.doc_engine = doc_engine or DocumentUnderstandingEngine()

    def answer_visual_question(
        self,
        question: str,
        raw_image_bytes: bytes,
        ocr_boxes: Optional[List[OCRTextBox]] = None,
    ) -> GroundedVQAResponse:
        vis_feat = self.image_engine.analyze_image(raw_image_bytes)
        boxes = ocr_boxes or []
        doc_report = self.doc_engine.analyze_document_layout(boxes)

        q_type = self._classify_question_type(question)
        q_tokens = {w.lower().strip(".,?!") for w in question.split() if len(w) > 2}

        # 1. Match question terms against OCR boxes for spatial grounding
        best_box: Optional[OCRTextBox] = None
        best_overlap = 0.0
        matched_snippets: List[str] = []

        for box in boxes:
            b_tokens = {w.lower().strip(".,?!:") for w in box.text.split() if len(w) > 1}
            ov = len(q_tokens & b_tokens) / float(max(1, len(q_tokens)))
            if ov > best_overlap:
                best_overlap = ov
                best_box = box
            if ov > 0:
                matched_snippets.append(box.text)

        # 2. Check structured Key-Value pairs first for exact lookup questions (highest token overlap first)
        scored_kv = sorted(
            doc_report.extracted_key_values.items(),
            key=lambda kv_item: sum(1 for qt in q_tokens if qt in kv_item[0].lower()),
            reverse=True,
        )
        for k, v in scored_kv:
            if any(qt in k.lower() for qt in q_tokens):
                bbox = (
                    (best_box.x_min, best_box.y_min, best_box.x_max, best_box.y_max)
                    if best_box
                    else (0.1, 0.1, 0.9, 0.3)
                )
                return GroundedVQAResponse(
                    question=question,
                    answer=f"The {k} is **{v}**.",
                    question_type="ocr_lookup",
                    grounded_bounding_box=bbox,
                    supporting_ocr_snippets=[f"{k}: {v}"],
                    confidence=0.96,
                )

        # 3. Synthesize grounded response from best OCR box or salient visual patch
        if best_box is not None and best_overlap > 0.0:
            bbox = (best_box.x_min, best_box.y_min, best_box.x_max, best_box.y_max)
            ans = (
                f"Grounded in region `{best_box.box_id}` ([{bbox[0]:.2f}, {bbox[1]:.2f}, "
                f"{bbox[2]:.2f}, {bbox[3]:.2f}]): **{best_box.text}**"
            )
            conf = round(min(0.98, 0.78 + best_overlap * 0.25), 4)
        else:
            top_region = vis_feat.salient_regions[0] if vis_feat.salient_regions else {
                "region_id": "tile_r0_c0", "norm_x": 0.0, "norm_y": 0.0
            }
            rx = float(top_region["norm_x"])
            ry = float(top_region["norm_y"])
            bbox = (rx, ry, min(1.0, rx + 0.5), min(1.0, ry + 0.5))
            ans = (
                f"Visual inspection of {vis_feat.grid_plan.width}x{vis_feat.grid_plan.height} "
                f"({vis_feat.grid_plan.image_format}, AnyRes grid {vis_feat.grid_plan.selected_grid}) "
                f"identifies primary visual focus in `{top_region['region_id']}`."
            )
            conf = 0.86

        return GroundedVQAResponse(
            question=question,
            answer=ans,
            question_type=q_type,
            grounded_bounding_box=bbox,
            supporting_ocr_snippets=matched_snippets[:4],
            confidence=conf,
        )

    @staticmethod
    def _classify_question_type(question: str) -> str:
        q = question.lower()
        if any(w in q for w in ("where", "located", "bounding box", "position", "top", "bottom")):
            return "spatial_grounding"
        if any(w in q for w in ("how much", "total", "percentage", "trend", "chart", "graph", "number")):
            return "chart_numeric"
        if any(w in q for w in ("what does it say", "text", "read", "invoice", "title", "label")):
            return "ocr_lookup"
        return "holistic_scene"
