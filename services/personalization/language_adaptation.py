from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class LanguageAdaptationProfile:
    primary_language: str       # "en", "hi-Latn" (Hinglish), "hi-Deva" (Hindi Devanagari)
    script_detected: str        # "Latin", "Devanagari", "Mixed"
    code_switching_index: float # [0.0, 1.0] ratio of Hindi/Hinglish tokens mixed with English
    hinglish_markers_found: List[str] = field(default_factory=list)
    keep_technical_terms_english: bool = True
    response_language_directive: str = ""


class LanguageAdaptationEngine:
    """
    Detects English, Devanagari Hindi, and Romanized Hinglish code-switching,
    synthesizing tailored linguistic style directives for the LLM generator.
    """

    ROMAN_HINGLISH_LEXICON = {
        "pahele", "pahle", "pehle", "mai", "main", "aur", "bhi", "banana",
        "chahata", "chahta", "hu", "hoon", "tumhe", "tum", "is", "isko",
        "iska", "uske", "uska", "hisab", "se", "rha", "raha", "likho",
        "likhna", "sabhi", "ka", "ke", "ki", "ko", "do", "sab", "kuch",
        "ho", "lo", "niche", "aage", "abhi", "kaise", "kya", "kyu",
        "accha", "theek", "hai", "hain", "karo", "karna", "chahiye",
    }

    def detect_and_adapt(self, user_text: str) -> LanguageAdaptationProfile:
        if not user_text or not user_text.strip():
            return LanguageAdaptationProfile(
                primary_language="en",
                script_detected="Latin",
                code_switching_index=0.0,
                response_language_directive="Respond in clear, professional English.",
            )

        # 1. Check Unicode Devanagari character presence (U+0900..U+097F)
        alpha_chars = [ch for ch in user_text if ch.isalpha()]
        deva_chars = [ch for ch in alpha_chars if 0x0900 <= ord(ch) <= 0x097F]
        deva_ratio = len(deva_chars) / float(max(1, len(alpha_chars)))

        # 2. Check Romanized Hinglish lexical markers
        tokens = [w.lower().strip(".,?!:;()[]\"'") for w in re.findall(r"[a-zA-Z]+", user_text)]
        matched_hinglish = [t for t in tokens if t in self.ROMAN_HINGLISH_LEXICON]
        unique_hinglish = sorted(set(matched_hinglish))
        hinglish_ratio = len(matched_hinglish) / float(max(1, len(tokens)))

        if deva_ratio >= 0.40:
            lang = "hi-Deva"
            script = "Devanagari" if deva_ratio >= 0.80 else "Mixed"
            csi = round(1.0 - deva_ratio, 4)
            directive = (
                "Respond in natural Hindi (Devanagari script) while keeping software engineering "
                "terms, code identifiers, and mathematical formulas in standard English."
            )
        elif len(unique_hinglish) >= 2 or hinglish_ratio >= 0.12:
            lang = "hi-Latn"
            script = "Latin"
            csi = round(min(1.0, hinglish_ratio * 2.5), 4)
            directive = (
                "Match the user's natural Romanized Hinglish + Technical English register "
                "for explanations and summaries, while delivering 100% standard, production-grade "
                "English code, docstrings, and architectural specifications."
            )
        else:
            lang = "en"
            script = "Latin"
            csi = 0.0
            directive = "Respond in crisp, direct technical English."

        return LanguageAdaptationProfile(
            primary_language=lang,
            script_detected=script,
            code_switching_index=csi,
            hinglish_markers_found=unique_hinglish,
            keep_technical_terms_english=True,
            response_language_directive=directive,
        )
