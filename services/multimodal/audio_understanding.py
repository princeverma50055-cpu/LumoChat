from __future__ import annotations

import io
import math
import struct
import wave
from dataclasses import dataclass, field
from typing import List, Tuple

try:  # dual-import-guard
    from .speech_emotion_features import ProsodicEmotionProfile, SpeechEmotionExtractor
except ImportError:
    from speech_emotion_features import ProsodicEmotionProfile, SpeechEmotionExtractor


@dataclass
class VADSpeechSegment:
    segment_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    mean_rms_db: float


@dataclass
class AudioUnderstandingReport:
    sample_rate_hz: int
    num_channels: int
    duration_seconds: float
    snr_db: float
    acoustic_scene: str  # "clean_speech", "noisy_speech", "music_or_tonal", "silence"
    speech_ratio: float
    vad_segments: List[VADSpeechSegment] = field(default_factory=list)
    prosody_emotion: ProsodicEmotionProfile | None = None


class AudioUnderstandingEngine:
    """
    Parses RIFF WAV containers, runs short-time Energy + Zero-Crossing Rate (ZCR)
    Voice Activity Detection (VAD), estimates SNR in dB, and extracts speaker prosody.
    """

    def __init__(self, emotion_extractor: SpeechEmotionExtractor | None = None) -> None:
        self.emotion_extractor = emotion_extractor or SpeechEmotionExtractor()

    def analyze_wav_bytes(self, wav_bytes: bytes) -> AudioUnderstandingReport:
        samples, sample_rate, channels = self.decode_wav_to_normalized_mono(wav_bytes)
        duration = round(len(samples) / float(max(1, sample_rate)), 3)

        vad_segments, snr_db, zcr_mean = self._run_adaptive_vad(samples, sample_rate)
        voiced_dur = sum(seg.duration_sec for seg in vad_segments)
        speech_ratio = round(min(1.0, voiced_dur / max(0.001, duration)), 4)

        if speech_ratio < 0.05:
            scene = "silence"
        elif zcr_mean < 0.04 and speech_ratio > 0.85:
            scene = "music_or_tonal"
        elif snr_db >= 14.0:
            scene = "clean_speech"
        else:
            scene = "noisy_speech"

        emotion_profile = self.emotion_extractor.analyze_pcm_samples(samples, sample_rate)

        return AudioUnderstandingReport(
            sample_rate_hz=sample_rate,
            num_channels=channels,
            duration_seconds=duration,
            snr_db=snr_db,
            acoustic_scene=scene,
            speech_ratio=speech_ratio,
            vad_segments=vad_segments,
            prosody_emotion=emotion_profile,
        )

    @staticmethod
    def decode_wav_to_normalized_mono(
        wav_bytes: bytes,
    ) -> Tuple[List[float], int, int]:
        """Decodes 16-bit PCM RIFF WAV bytes into normalized float samples in [-1.0, 1.0]."""
        if wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                sampwidth = wf.getsampwidth()
                n_frames = wf.getnframes()
                raw_frames = wf.readframes(n_frames)

                if sampwidth == 2:
                    total_shorts = len(raw_frames) // 2
                    unpacked = struct.unpack(f"<{total_shorts}h", raw_frames[: total_shorts * 2])
                    # Downmix to mono if stereo
                    mono = [
                        unpacked[i] / 32768.0
                        for i in range(0, len(unpacked), max(1, channels))
                    ]
                    return mono, sample_rate, channels

        # Fallback raw 16-bit PCM interpretation if headerless
        total_shorts = len(wav_bytes) // 2
        if total_shorts == 0:
            return [0.0] * 1600, 16000, 1
        unpacked = struct.unpack(f"<{total_shorts}h", wav_bytes[: total_shorts * 2])
        return [s / 32768.0 for s in unpacked], 16000, 1

    @staticmethod
    def _run_adaptive_vad(
        samples: List[float], sample_rate: int
    ) -> Tuple[List[VADSpeechSegment], float, float]:
        frame_size = max(64, int(sample_rate * 0.025))  # 25 ms window
        energies: List[float] = []
        zcrs: List[float] = []

        for i in range(0, len(samples), frame_size):
            chunk = samples[i : i + frame_size]
            if not chunk:
                continue
            rms = math.sqrt(sum(x * x for x in chunk) / float(len(chunk)))
            energies.append(rms)

            crossings = sum(
                1 for j in range(len(chunk) - 1) if (chunk[j] >= 0) != (chunk[j + 1] >= 0)
            )
            zcrs.append(crossings / float(len(chunk)))

        if not energies:
            return [], 0.0, 0.0

        sorted_e = sorted(energies)
        noise_floor = max(1e-5, sorted_e[max(0, int(len(sorted_e) * 0.15))])
        peak_signal = max(1e-4, sorted_e[min(len(sorted_e) - 1, int(len(sorted_e) * 0.90))])
        snr_db = round(20.0 * math.log10(peak_signal / noise_floor), 2)

        threshold = max(0.012, noise_floor * 2.2)
        frame_dur = frame_size / float(sample_rate)

        segments: List[VADSpeechSegment] = []
        in_speech = False
        seg_start = 0.0
        seg_energies: List[float] = []

        for idx, e in enumerate(energies):
            t_sec = idx * frame_dur
            if e >= threshold:
                if not in_speech:
                    in_speech = True
                    seg_start = t_sec
                    seg_energies = [e]
                else:
                    seg_energies.append(e)
            elif in_speech:
                in_speech = False
                seg_end = t_sec
                if (seg_end - seg_start) >= 0.05:
                    mean_e = sum(seg_energies) / len(seg_energies)
                    segments.append(
                        VADSpeechSegment(
                            segment_index=len(segments) + 1,
                            start_sec=round(seg_start, 3),
                            end_sec=round(seg_end, 3),
                            duration_sec=round(seg_end - seg_start, 3),
                            mean_rms_db=round(20.0 * math.log10(max(1e-5, mean_e)), 2),
                        )
                    )

        if in_speech:
            seg_end = len(energies) * frame_dur
            mean_e = sum(seg_energies) / max(1, len(seg_energies))
            segments.append(
                VADSpeechSegment(
                    segment_index=len(segments) + 1,
                    start_sec=round(seg_start, 3),
                    end_sec=round(seg_end, 3),
                    duration_sec=round(seg_end - seg_start, 3),
                    mean_rms_db=round(20.0 * math.log10(max(1e-5, mean_e)), 2),
                )
            )

        mean_zcr = round(sum(zcrs) / float(len(zcrs)), 4)
        return segments, snr_db, mean_zcr
