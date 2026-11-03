from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .audio_transcription import AudioTranscriptionEngine
except ImportError:
    from audio_transcription import AudioTranscriptionEngine
try:  # dual-import-guard
    from .audio_understanding import AudioUnderstandingEngine
except ImportError:
    from audio_understanding import AudioUnderstandingEngine
try:  # dual-import-guard
    from .document_understanding import DocumentUnderstandingEngine
except ImportError:
    from document_understanding import DocumentUnderstandingEngine
try:  # dual-import-guard
    from .frame_extractor import SmartVideoFrameExtractor
except ImportError:
    from frame_extractor import SmartVideoFrameExtractor
try:  # dual-import-guard
    from .image_ocr import OCRTextBox, SpatialOCREngine
except ImportError:
    from image_ocr import OCRTextBox, SpatialOCREngine
try:  # dual-import-guard
    from .image_understanding import ImageUnderstandingEngine
except ImportError:
    from image_understanding import ImageUnderstandingEngine
try:  # dual-import-guard
    from .modality_fusion import CrossModalFusionEngine, ModalityInputStream
except ImportError:
    from modality_fusion import CrossModalFusionEngine, ModalityInputStream
try:  # dual-import-guard
    from .multimodal_context import AssembledMultimodalContext, MultimodalContentBlock, MultimodalContextAssembler
except ImportError:
    from multimodal_context import AssembledMultimodalContext, MultimodalContentBlock, MultimodalContextAssembler
try:  # dual-import-guard
    from .speech_emotion_features import SpeechEmotionExtractor
except ImportError:
    from speech_emotion_features import SpeechEmotionExtractor
try:  # dual-import-guard
    from .video_understanding import VideoUnderstandingEngine
except ImportError:
    from video_understanding import VideoUnderstandingEngine
try:  # dual-import-guard
    from .visual_question_answering import VisualQuestionAnsweringEngine
except ImportError:
    from visual_question_answering import VisualQuestionAnsweringEngine


@dataclass
class MultimodalEnvelopeRequest:
    prompt: str
    image_bytes_list: List[bytes] = field(default_factory=list)
    ocr_boxes: List[OCRTextBox] = field(default_factory=list)
    audio_wav_bytes: Optional[bytes] = None
    video_frames_bytes: List[bytes] = field(default_factory=list)
    video_fps: float = 2.0


@dataclass
class UnifiedMultimodalResponse:
    active_modalities: List[str]
    target_model_slug: str
    assembled_prompt_context: str
    vqa_answer: Optional[str]
    document_kv_fields: Dict[str, str]
    audio_transcript: Optional[str]
    speaker_emotion: Optional[str]
    video_timeline_summary: Optional[str]
    modality_attention_weights: Dict[str, float]
    cross_modal_coherence: float
    total_multimodal_tokens: int
    rope_3d_grid_count: int
    latency_ms: float


class LumoMultimodalRouter:
    """
    Master Multimodal Orchestrator for LUMO.
    Routes and fuses Text, Vision (AnyRes + VQA), Document Layout (XY-Cut + Tables),
    Audio (VAD + Whisper ASR + Prosodic Emotion), and Video (Shot-Boundary Keyframes).
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self.image_engine = ImageUnderstandingEngine(embedding_dim=embedding_dim)
        self.ocr_engine = SpatialOCREngine()
        self.doc_engine = DocumentUnderstandingEngine(self.ocr_engine)
        self.vqa_engine = VisualQuestionAnsweringEngine(self.image_engine, self.doc_engine)
        self.emotion_extractor = SpeechEmotionExtractor()
        self.audio_engine = AudioUnderstandingEngine(self.emotion_extractor)
        self.transcription_engine = AudioTranscriptionEngine(self.audio_engine)
        self.frame_extractor = SmartVideoFrameExtractor()
        self.video_engine = VideoUnderstandingEngine(
            self.frame_extractor, self.image_engine, self.transcription_engine
        )
        self.fusion_engine = CrossModalFusionEngine(embedding_dim=embedding_dim)
        self.context_assembler = MultimodalContextAssembler(max_context_tokens=8192)

    def process_multimodal_request(
        self, request: MultimodalEnvelopeRequest
    ) -> UnifiedMultimodalResponse:
        start_t = time.perf_counter()

        active_modalities: List[str] = ["text"]
        streams: List[ModalityInputStream] = [
            ModalityInputStream(
                modality="text",
                embedding=self._embed_text(request.prompt),
                confidence_reliability=0.95,
            )
        ]
        context_blocks: List[MultimodalContentBlock] = []

        vqa_answer: Optional[str] = None
        doc_kvs: Dict[str, str] = {}
        audio_transcript: Optional[str] = None
        speaker_emotion: Optional[str] = None
        video_summary: Optional[str] = None

        # 1. Process Images + VQA + Document Layout OCR
        if request.image_bytes_list:
            active_modalities.append("vision")
            first_img = request.image_bytes_list[0]
            vis_feat = self.image_engine.analyze_image(first_img)
            vqa_res = self.vqa_engine.answer_visual_question(
                question=request.prompt,
                raw_image_bytes=first_img,
                ocr_boxes=request.ocr_boxes,
            )
            vqa_answer = vqa_res.answer

            streams.append(
                ModalityInputStream(
                    modality="vision",
                    embedding=vis_feat.global_embedding,
                    confidence_reliability=vqa_res.confidence,
                )
            )
            gx, gy = vis_feat.grid_plan.selected_grid
            context_blocks.append(
                MultimodalContentBlock(
                    modality="image",
                    content_summary=f"Image ({vis_feat.grid_plan.width}x{vis_feat.grid_plan.height}): {vqa_res.answer}",
                    estimated_tokens=vis_feat.grid_plan.total_visual_tokens,
                    grid_thw=(1, gy, gx),
                )
            )

        if request.ocr_boxes:
            active_modalities.append("document")
            doc_rep = self.doc_engine.analyze_document_layout(request.ocr_boxes)
            doc_kvs = doc_rep.extracted_key_values
            context_blocks.append(
                MultimodalContentBlock(
                    modality="document",
                    content_summary=doc_rep.full_structured_markdown,
                    estimated_tokens=max(16, len(doc_rep.full_structured_markdown.split())),
                    grid_thw=(1, 2, 2),
                )
            )

        # 2. Process Audio Stream (VAD + Timestamped ASR + Prosody Emotion)
        if request.audio_wav_bytes:
            active_modalities.append("audio")
            aud_rep = self.audio_engine.analyze_wav_bytes(request.audio_wav_bytes)
            asr_rep = self.transcription_engine.transcribe_with_timestamps(
                request.audio_wav_bytes, raw_transcript_text=request.prompt
            )
            audio_transcript = asr_rep.full_transcript
            speaker_emotion = (
                aud_rep.prosody_emotion.dominant_emotion
                if aud_rep.prosody_emotion
                else "calm"
            )

            streams.append(
                ModalityInputStream(
                    modality="audio",
                    embedding=self._embed_text(audio_transcript),
                    confidence_reliability=asr_rep.mean_word_confidence,
                )
            )
            context_blocks.append(
                MultimodalContentBlock(
                    modality="audio",
                    content_summary=(
                        f"Transcript ({aud_rep.acoustic_scene}, SNR={aud_rep.snr_db}dB, "
                        f"emotion={speaker_emotion}): {audio_transcript}"
                    ),
                    estimated_tokens=max(16, int(aud_rep.duration_seconds * 25)),
                    grid_thw=(max(1, len(aud_rep.vad_segments)), 1, 1),
                )
            )

        # 3. Process Video Frame Sequence
        if request.video_frames_bytes:
            active_modalities.append("video")
            vid_rep = self.video_engine.analyze_video_stream(
                frames_bytes=request.video_frames_bytes,
                fps=request.video_fps,
                audio_wav_bytes=request.audio_wav_bytes,
                transcript_hint=audio_transcript,
            )
            video_summary = vid_rep.timeline_markdown_summary
            streams.append(
                ModalityInputStream(
                    modality="video",
                    embedding=vid_rep.spatio_temporal_embedding,
                    confidence_reliability=0.90,
                )
            )
            context_blocks.append(
                MultimodalContentBlock(
                    modality="video",
                    content_summary=vid_rep.timeline_markdown_summary,
                    estimated_tokens=vid_rep.keyframes_retained * 144,
                    grid_thw=(vid_rep.keyframes_retained, 2, 2),
                )
            )

        # Append user text prompt block last
        context_blocks.append(
            MultimodalContentBlock(
                modality="text",
                content_summary=request.prompt,
                estimated_tokens=max(4, len(request.prompt.split())),
                grid_thw=(1, 1, 1),
            )
        )

        # 4. Cross-Modal Attention Fusion & 3D-RoPE Context Assembly
        fusion_res = self.fusion_engine.fuse_modalities(streams)
        assembled: AssembledMultimodalContext = self.context_assembler.assemble_context(
            context_blocks
        )

        target_model = (
            "lumo-vision-7b"
            if any(m in active_modalities for m in ("vision", "video", "document"))
            else "lumo-7b-instruct"
        )
        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)

        return UnifiedMultimodalResponse(
            active_modalities=active_modalities,
            target_model_slug=target_model,
            assembled_prompt_context=assembled.formatted_prompt,
            vqa_answer=vqa_answer,
            document_kv_fields=doc_kvs,
            audio_transcript=audio_transcript,
            speaker_emotion=speaker_emotion,
            video_timeline_summary=video_summary,
            modality_attention_weights=fusion_res.modality_attention_weights,
            cross_modal_coherence=fusion_res.cross_modal_alignment_coherence,
            total_multimodal_tokens=assembled.total_tokens_used,
            rope_3d_grid_count=len(assembled.rope_3d_positions),
            latency_ms=elapsed_ms,
        )

    def _embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.embedding_dim
        for idx, tok in enumerate(text.lower().split()):
            h = hashlib.sha256(f"{idx}:{tok}".encode("utf-8")).digest()
            bucket = int.from_bytes(h[:4], "little") % self.embedding_dim
            sign = 1.0 if (h[4] % 2 == 0) else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]


# Singleton instance for LUMO Multimodal service imports
lumo_multimodal_router = LumoMultimodalRouter()
