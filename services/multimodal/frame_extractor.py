from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ExtractedVideoFrame:
    frame_index: int
    timestamp_sec: float
    is_shot_boundary: bool
    histogram_chi_sq_distance: float
    sharpness_score: float
    perceptual_hash: str
    frame_bytes: bytes = field(repr=False, default=b"")


@dataclass
class KeyframeExtractionReport:
    total_input_frames: int
    selected_keyframes_count: int
    shot_boundaries_detected: int
    compression_ratio: float
    keyframes: List[ExtractedVideoFrame] = field(default_factory=list)


class SmartVideoFrameExtractor:
    """
    Selects non-redundant, sharp keyframes from video frame streams using
    Chi-Square histogram shot-boundary detection and Laplacian sharpness scoring.
    """

    def __init__(
        self,
        shot_boundary_chi_sq_threshold: float = 0.22,
        min_sharpness_threshold: float = 15.0,
        max_keyframes: int = 16,
    ) -> None:
        self.chi_sq_threshold = shot_boundary_chi_sq_threshold
        self.min_sharpness = min_sharpness_threshold
        self.max_keyframes = max(1, max_keyframes)

    def extract_keyframes(
        self,
        frames_bytes: List[bytes],
        fps: float = 2.0,
    ) -> KeyframeExtractionReport:
        if not frames_bytes:
            return KeyframeExtractionReport(0, 0, 0, 1.0, [])

        prev_hist: List[float] | None = None
        seen_hashes: set[str] = set()
        candidates: List[ExtractedVideoFrame] = []
        shot_boundaries = 0

        for idx, raw in enumerate(frames_bytes):
            ts = round(idx / max(0.1, fps), 3)
            hist = self._compute_16bin_histogram(raw)
            sharpness = self._estimate_laplacian_sharpness(raw)
            p_hash = self._compute_dhash(raw)

            chi_dist = (
                self.compute_chi_square_distance(prev_hist, hist)
                if prev_hist is not None
                else 1.0
            )
            is_boundary = (idx == 0) or (chi_dist >= self.chi_sq_threshold)
            if is_boundary:
                shot_boundaries += 1

            prev_hist = hist

            # Skip near-identical perceptual duplicates unless it is the first frame
            if p_hash in seen_hashes and not is_boundary:
                continue
            seen_hashes.add(p_hash)

            candidates.append(
                ExtractedVideoFrame(
                    frame_index=idx,
                    timestamp_sec=ts,
                    is_shot_boundary=is_boundary,
                    histogram_chi_sq_distance=round(chi_dist, 4),
                    sharpness_score=sharpness,
                    perceptual_hash=p_hash,
                    frame_bytes=raw,
                )
            )

        # Prioritize shot boundaries and highest sharpness frames up to max_keyframes
        candidates.sort(
            key=lambda f: (1 if f.is_shot_boundary else 0, f.histogram_chi_sq_distance, f.sharpness_score),
            reverse=True,
        )
        selected = sorted(candidates[: self.max_keyframes], key=lambda f: f.frame_index)
        comp_ratio = round(len(frames_bytes) / float(max(1, len(selected))), 2)

        return KeyframeExtractionReport(
            total_input_frames=len(frames_bytes),
            selected_keyframes_count=len(selected),
            shot_boundaries_detected=shot_boundaries,
            compression_ratio=comp_ratio,
            keyframes=selected,
        )

    @staticmethod
    def _compute_16bin_histogram(raw: bytes) -> List[float]:
        bins = [0] * 16
        sample = raw[:4096] or b"\x00"
        for b in sample:
            bins[b >> 4] += 1
        n = float(len(sample))
        return [c / n for c in bins]

    @staticmethod
    def compute_chi_square_distance(h1: List[float], h2: List[float]) -> float:
        """Chi-Square histogram distance: 0.5 * sum( (h1 - h2)^2 / (h1 + h2 + eps) )."""
        return 0.5 * sum(
            ((a - b) ** 2) / (a + b + 1e-9)
            for a, b in zip(h1, h2)
        )

    @staticmethod
    def _estimate_laplacian_sharpness(raw: bytes) -> float:
        sample = list(raw[:1024])
        if len(sample) < 3:
            return 50.0
        second_diffs = [
            abs(sample[i - 1] - 2 * sample[i] + sample[i + 1])
            for i in range(1, len(sample) - 1)
        ]
        mean_d = sum(second_diffs) / float(len(second_diffs))
        var_d = sum((d - mean_d) ** 2 for d in second_diffs) / float(len(second_diffs))
        return round(var_d / 100.0, 2)

    @staticmethod
    def _compute_dhash(raw: bytes) -> str:
        return hashlib.md5(raw[:512]).hexdigest()[:16]
