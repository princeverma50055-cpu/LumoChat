from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

try:  # dual-import-guard
    from .audio_transcription import AudioTranscriptionEngine
except ImportError:
    from audio_transcription import AudioTranscriptionEngine
try:  # dual-import-guard
    from .frame_extractor import ExtractedVideoFrame, SmartVideoFrameExtractor
except ImportError:
    from frame_extractor import ExtractedVideoFrame, SmartVideoFrameExtractor
try:  # dual-import-guard
    from .image_understanding import ImageUnderstandingEngine
except ImportError:
    from image_understanding import ImageUnderstandingEngine


@dataclass
class TemporalVideoEvent:
    event_id: str
    start_sec: float
    end_sec: float
    keyframe_index: int
    visual_summary: str
    synchronized_speech: str
    salience_score: float


@dataclass
class VideoUnderstandingReport:
    duration_seconds: float
    total_frames_scanned: int
    keyframes_retained: int
    temporal_events: List[TemporalVideoEvent]
    timeline_markdown_summary: str
    spatio_temporal_embedding: List[float] = field(default_factory=list)


class VideoUnderstandingEngine:
    """
    Aligns visual shot-boundary keyframes with timestamped audio transcripts
    to produce a synchronized temporal event timeline and video embedding.
    """

    def __init__(
        self,
        frame_extractor: Optional[SmartVideoFrameExtractor] = None,
        image_engine: Optional[ImageUnderstandingEngine] = None,
        transcription_engine: Optional[AudioTranscriptionEngine] = None,
    ) -> None:
        self.frame_extractor = frame_extractor or SmartVideoFrameExtractor()
        self.image_engine = image_engine or ImageUnderstandingEngine()
        self.transcription_engine = transcription_engine or AudioTranscriptionEngine()

    def analyze_video_stream(
        self,
        frames_bytes: List[bytes],
        fps: float = 2.0,
        audio_wav_bytes: Optional[bytes] = None,
        transcript_hint: Optional[str] = None,
    ) -> VideoUnderstandingReport:
        kf_report = self.frame_extractor.extract_keyframes(frames_bytes, fps=fps)
        total_duration = round(len(frames_bytes) / max(0.1, fps), 2)

        transcript_segs = []
        if audio_wav_bytes:
            asr_res = self.transcription_engine.transcribe_with_timestamps(
                audio_wav_bytes, raw_transcript_text=transcript_hint
            )
            transcript_segs = asr_res.segments

        events: List[TemporalVideoEvent] = []
        pooled_vec: List[float] = [0.0] * self.image_engine.embedding_dim

        for idx, kf in enumerate(kf_report.keyframes):
            next_ts = (
                kf_report.keyframes[idx + 1].timestamp_sec
                if idx + 1 < len(kf_report.keyframes)
                else max(kf.timestamp_sec + (1.0 / max(0.1, fps)), total_duration)
            )

            vis_rep = self.image_engine.analyze_image(kf.frame_bytes)
            for d_idx, val in enumerate(vis_rep.global_embedding):
                pooled_vec[d_idx] += val

            matched_speech = [
                s.text
                for s in transcript_segs
                if max(kf.timestamp_sec, s.start_sec) <= min(next_ts, s.end_sec + 0.5)
            ]
            speech_str = " ".join(matched_speech) if matched_speech else (transcript_hint or "Visual scene transition")

            events.append(
                TemporalVideoEvent(
                    event_id=f"evt_{idx + 1:02d}",
                    start_sec=kf.timestamp_sec,
                    end_sec=round(next_ts, 3),
                    keyframe_index=kf.frame_index,
                    visual_summary=(
                        f"Shot {idx + 1} ({vis_rep.grid_plan.width}x{vis_rep.grid_plan.height}, "
                        f"sharpness={kf.sharpness_score})"
                    ),
                    synchronized_speech=speech_str,
                    salience_score=round(min(1.0, 0.65 + kf.histogram_chi_sq_distance), 4),
                )
            )

        n_kf = max(1, len(kf_report.keyframes))
        pooled_vec = [round(v / float(n_kf), 6) for v in pooled_vec]

        timeline_md = "\n".join(
            f"- **[{e.start_sec:.1f}s - {e.end_sec:.1f}s]** {e.visual_summary} | *Audio*: \"{e.synchronized_speech}\""
            for e in events
        )

        return VideoUnderstandingReport(
            duration_seconds=total_duration,
            total_frames_scanned=len(frames_bytes),
            keyframes_retained=len(kf_report.keyframes),
            temporal_events=events,
            timeline_markdown_summary=timeline_md,
            spatio_temporal_embedding=pooled_vec,
        )
