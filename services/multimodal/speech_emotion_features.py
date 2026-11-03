from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ProsodicEmotionProfile:
    dominant_emotion: str  # "calm", "confident_engaged", "stressed_urgent", "hesitant"
    arousal_score: float   # [0.0, 1.0] (low energy -> high activation)
    valence_score: float   # [0.0, 1.0] (negative -> positive affect)
    mean_pitch_f0_hz: float
    pitch_std_hz: float
    jitter_relative_pct: float
    shimmer_relative_pct: float
    mean_teager_energy: float
    speaking_rate_syllables_per_sec: float


class SpeechEmotionExtractor:
    """
    Extracts prosodic, pitch (F0), jitter, shimmer, and Teager Energy Operator (TEO)
    features from 16-bit mono PCM audio samples to classify speaker emotional state.
    """

    def analyze_pcm_samples(
        self, pcm_samples: List[float], sample_rate: int = 16000
    ) -> ProsodicEmotionProfile:
        if not pcm_samples or len(pcm_samples) < 256:
            return ProsodicEmotionProfile(
                dominant_emotion="calm",
                arousal_score=0.35,
                valence_score=0.65,
                mean_pitch_f0_hz=145.0,
                pitch_std_hz=12.0,
                jitter_relative_pct=0.8,
                shimmer_relative_pct=2.1,
                mean_teager_energy=0.02,
                speaking_rate_syllables_per_sec=3.8,
            )

        frame_len = int(sample_rate * 0.030)  # 30 ms frames
        hop_len = int(sample_rate * 0.015)    # 15 ms hop

        f0_values: List[float] = []
        frame_peak_amps: List[float] = []
        teo_values: List[float] = []
        voiced_frames = 0

        for start in range(0, max(1, len(pcm_samples) - frame_len), hop_len):
            frame = pcm_samples[start : start + frame_len]
            rms = math.sqrt(sum(s * s for s in frame) / float(len(frame)))
            if rms < 0.015:
                continue  # Unvoiced / silence frame

            voiced_frames += 1
            frame_peak_amps.append(max(abs(s) for s in frame))

            f0 = self._estimate_f0_autocorrelation(frame, sample_rate)
            if 65.0 <= f0 <= 450.0:
                f0_values.append(f0)

            teo_values.append(self._compute_teager_energy(frame))

        mean_f0 = (sum(f0_values) / float(len(f0_values))) if f0_values else 150.0
        f0_var = (
            sum((f - mean_f0) ** 2 for f in f0_values) / float(len(f0_values))
            if len(f0_values) > 1
            else 100.0
        )
        std_f0 = math.sqrt(f0_var)

        jitter = self._compute_relative_perturbation(f0_values)
        shimmer = self._compute_relative_perturbation(frame_peak_amps)
        mean_teo = (sum(teo_values) / float(len(teo_values))) if teo_values else 0.02

        duration_sec = max(0.1, len(pcm_samples) / float(sample_rate))
        syllable_rate = round(min(9.0, (voiced_frames * 0.015 / duration_sec) * 5.2), 2)

        arousal, valence, emotion = self._map_circumplex_emotion(
            mean_f0, std_f0, jitter, mean_teo, syllable_rate
        )

        return ProsodicEmotionProfile(
            dominant_emotion=emotion,
            arousal_score=arousal,
            valence_score=valence,
            mean_pitch_f0_hz=round(mean_f0, 2),
            pitch_std_hz=round(std_f0, 2),
            jitter_relative_pct=round(jitter * 100.0, 3),
            shimmer_relative_pct=round(shimmer * 100.0, 3),
            mean_teager_energy=round(mean_teo, 5),
            speaking_rate_syllables_per_sec=syllable_rate,
        )

    @staticmethod
    def _estimate_f0_autocorrelation(frame: List[float], sample_rate: int) -> float:
        """Estimates fundamental frequency F0 in [70 Hz, 400 Hz] via normalized autocorrelation."""
        min_lag = max(1, int(sample_rate / 400.0))
        max_lag = min(len(frame) - 2, int(sample_rate / 70.0))
        if max_lag <= min_lag:
            return 150.0

        best_lag = min_lag
        best_corr = -1e9
        n = len(frame)

        # Sub-sample lags by 2 for fast O(N) execution
        for lag in range(min_lag, max_lag, 2):
            corr = sum(frame[i] * frame[i + lag] for i in range(0, n - lag, 2))
            if corr > best_corr:
                best_corr = corr
                best_lag = lag

        return sample_rate / float(max(1, best_lag))

    @staticmethod
    def _compute_teager_energy(frame: List[float]) -> float:
        """Teager-Kaiser Energy Operator: Psi[x(n)] = x(n)^2 - x(n-1)*x(n+1)."""
        if len(frame) < 3:
            return 0.0
        total = sum(
            abs((frame[i] * frame[i]) - (frame[i - 1] * frame[i + 1]))
            for i in range(1, len(frame) - 1, 2)
        )
        return total / float(max(1, (len(frame) - 2) // 2))

    @staticmethod
    def _compute_relative_perturbation(seq: List[float]) -> float:
        if len(seq) < 2:
            return 0.01
        mean_val = sum(seq) / float(len(seq)) or 1.0
        mean_diff = sum(abs(seq[i + 1] - seq[i]) for i in range(len(seq) - 1)) / float(len(seq) - 1)
        return min(0.25, mean_diff / abs(mean_val))

    @staticmethod
    def _map_circumplex_emotion(
        mean_f0: float,
        std_f0: float,
        jitter: float,
        teo: float,
        syllable_rate: float,
    ) -> Tuple[float, float, str]:
        pitch_norm = min(1.0, max(0.0, (mean_f0 - 90.0) / 220.0))
        teo_norm = min(1.0, teo * 8.0)
        rate_norm = min(1.0, syllable_rate / 6.5)

        arousal = round(min(1.0, 0.40 * pitch_norm + 0.35 * teo_norm + 0.25 * rate_norm), 4)
        valence = round(max(0.1, min(0.95, 0.75 - (jitter * 2.2) + (0.15 if 15.0 <= std_f0 <= 45.0 else -0.05))), 4)

        if arousal >= 0.70 and valence < 0.48:
            emotion = "stressed_urgent"
        elif arousal >= 0.55 and valence >= 0.50:
            emotion = "confident_engaged"
        elif arousal < 0.38 and syllable_rate < 2.8:
            emotion = "hesitant"
        else:
            emotion = "calm"

        return arousal, valence, emotion
