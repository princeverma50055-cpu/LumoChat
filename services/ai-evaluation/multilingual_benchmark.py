from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class MultilingualEvalSample:
    sample_id: str
    language_code: str  # "hi" (Hindi), "hi-Latn" (Hinglish), "ta" (Tamil), "en" (English)
    expected_script: str  # "Devanagari", "Latin", "Tamil"
    reference_text: str
    hypothesis_text: str


@dataclass
class MultilingualSampleScore:
    sample_id: str
    language_code: str
    chrf_plus_score: float
    script_purity_ratio: float
    length_ratio: float


@dataclass
class MultilingualBenchmarkReport:
    mean_chrf_plus: float
    mean_script_purity: float
    language_scores: Dict[str, float] = field(default_factory=dict)
    sample_results: List[MultilingualSampleScore] = field(default_factory=list)


class MultilingualBenchmarkEngine:
    """
    Evaluates Indic (Hindi, Hinglish, Tamil) and global multilingual fidelity
    using ChrF++ (character + word n-gram F-score) and Unicode block script purity.
    """

    UNICODE_SCRIPT_RANGES: Dict[str, Tuple[int, int]] = {
        "Devanagari": (0x0900, 0x097F),
        "Tamil": (0x0B80, 0x0BFF),
        "Bengali": (0x0980, 0x09FF),
        "Latin": (0x0041, 0x007A),
    }

    def compute_chrf_plus(
        self,
        reference: str,
        hypothesis: str,
        char_max_n: int = 6,
        word_max_n: int = 2,
        beta: float = 2.0,
    ) -> float:
        """Computes ChrF++ combining character n-grams (1..6) and word n-grams (1..2)."""
        if not reference.strip() or not hypothesis.strip():
            return 0.0

        f_scores: List[float] = []
        ref_no_space = "".join(reference.split())
        hyp_no_space = "".join(hypothesis.split())

        for n in range(1, char_max_n + 1):
            f_scores.append(
                self._ngram_f_beta(list(ref_no_space), list(hyp_no_space), n, beta)
            )

        ref_words = reference.lower().split()
        hyp_words = hypothesis.lower().split()
        for n in range(1, word_max_n + 1):
            f_scores.append(self._ngram_f_beta(ref_words, hyp_words, n, beta))

        return round((sum(f_scores) / float(len(f_scores))) * 100.0, 2)

    def compute_script_purity(self, text: str, expected_script: str) -> float:
        bounds = self.UNICODE_SCRIPT_RANGES.get(expected_script)
        if bounds is None:
            return 1.0
        lo, hi = bounds
        alpha_chars = [ch for ch in text if ch.isalpha()]
        if not alpha_chars:
            return 1.0

        in_script = sum(1 for ch in alpha_chars if lo <= ord(ch) <= hi)
        return round(in_script / float(len(alpha_chars)), 4)

    def evaluate_samples(
        self, samples: List[MultilingualEvalSample] | None = None
    ) -> MultilingualBenchmarkReport:
        eval_list = samples or self._default_multilingual_samples()
        results: List[MultilingualSampleScore] = []
        by_lang: Dict[str, List[float]] = {}

        for s in eval_list:
            chrf = self.compute_chrf_plus(s.reference_text, s.hypothesis_text)
            purity = self.compute_script_purity(s.hypothesis_text, s.expected_script)
            len_ratio = round(
                len(s.hypothesis_text.split()) / float(max(1, len(s.reference_text.split()))),
                4,
            )
            results.append(
                MultilingualSampleScore(
                    sample_id=s.sample_id,
                    language_code=s.language_code,
                    chrf_plus_score=chrf,
                    script_purity_ratio=purity,
                    length_ratio=len_ratio,
                )
            )
            by_lang.setdefault(s.language_code, []).append(chrf)

        mean_chrf = round(sum(r.chrf_plus_score for r in results) / float(max(1, len(results))), 2)
        mean_pur = round(sum(r.script_purity_ratio for r in results) / float(max(1, len(results))), 4)
        lang_summary = {k: round(sum(v) / float(len(v)), 2) for k, v in by_lang.items()}

        return MultilingualBenchmarkReport(
            mean_chrf_plus=mean_chrf,
            mean_script_purity=mean_pur,
            language_scores=lang_summary,
            sample_results=results,
        )

    @staticmethod
    def _ngram_f_beta(
        ref_seq: List[str], hyp_seq: List[str], n: int, beta: float
    ) -> float:
        if len(ref_seq) < n or len(hyp_seq) < n:
            return 0.0
        ref_ngrams = Counter(tuple(ref_seq[i : i + n]) for i in range(len(ref_seq) - n + 1))
        hyp_ngrams = Counter(tuple(hyp_seq[i : i + n]) for i in range(len(hyp_seq) - n + 1))

        overlap = sum(min(count, hyp_ngrams[gram]) for gram, count in ref_ngrams.items())
        prec = overlap / float(max(1, sum(hyp_ngrams.values())))
        rec = overlap / float(max(1, sum(ref_ngrams.values())))
        if prec + rec == 0.0:
            return 0.0
        b2 = beta * beta
        return ((1.0 + b2) * prec * rec) / ((b2 * prec) + rec)

    @staticmethod
    def _default_multilingual_samples() -> List[MultilingualEvalSample]:
        return [
            MultilingualEvalSample(
                sample_id="ML_01_HINDI",
                language_code="hi",
                expected_script="Devanagari",
                reference_text="ल्यूमो एक सुरक्षित और स्व-होस्टेड कृत्रिम बुद्धिमत्ता प्लेटफ़ॉर्म है।",
                hypothesis_text="ल्यूमो एक सुरक्षित और स्व-होस्टेड कृत्रिम बुद्धिमत्ता प्लेटफ़ॉर्म है।",
            ),
            MultilingualEvalSample(
                sample_id="ML_02_HINGLISH",
                language_code="hi-Latn",
                expected_script="Latin",
                reference_text="LUMO platform ko FastAPI aur Next.js ke saath deploy kiya gaya hai.",
                hypothesis_text="LUMO platform ko FastAPI aur Next.js ke saath deploy kiya gaya hai.",
            ),
        ]
