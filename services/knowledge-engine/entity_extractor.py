from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class ExtractedEntity:
    entity_id: str
    canonical_name: str
    surface_forms: List[str]
    entity_type: str  # "TECHNOLOGY", "ORGANIZATION", "PERSON", "DOMAIN", "METRIC", "CONCEPT"
    salience_score: float
    mention_count: int
    char_spans: List[Tuple[int, int]] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)


class TypedEntityExtractor:
    """
    Extracts, deduplicates, and canonicalizes typed named entities from raw text
    using domain gazetteers, structural regex patterns, and 3-gram Jaccard entity linking.
    """

    KNOWN_TECH_GAZETTEER: Dict[str, Tuple[str, str]] = {
        "nextjs": ("Next.js", "TECHNOLOGY"),
        "next.js": ("Next.js", "TECHNOLOGY"),
        "fastapi": ("FastAPI", "TECHNOLOGY"),
        "react": ("React", "TECHNOLOGY"),
        "nodejs": ("Node.js", "TECHNOLOGY"),
        "node.js": ("Node.js", "TECHNOLOGY"),
        "postgresql": ("PostgreSQL", "TECHNOLOGY"),
        "pgvector": ("pgvector", "TECHNOLOGY"),
        "docker": ("Docker", "TECHNOLOGY"),
        "redis": ("Redis", "TECHNOLOGY"),
        "vllm": ("vLLM", "TECHNOLOGY"),
        "ollama": ("Ollama", "TECHNOLOGY"),
        "langgraph": ("LangGraph", "TECHNOLOGY"),
        "graphrag": ("GraphRAG", "TECHNOLOGY"),
        "razorpay": ("Razorpay", "TECHNOLOGY"),
        "vercel": ("Vercel", "ORGANIZATION"),
        "supabase": ("Supabase", "ORGANIZATION"),
        "godaddy": ("GoDaddy", "ORGANIZATION"),
        "lumo": ("LUMO Platform", "TECHNOLOGY"),
        "projectxhub": ("ProjectX Hub", "ORGANIZATION"),
        "projectxhub.in": ("projectxhub.in", "DOMAIN"),
    }

    DOMAIN_REGEX = re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+(?:in|com|org|io|ai|dev|net)\b")
    VERSION_METRIC_REGEX = re.compile(r"\b(?:v?\d+\.\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:ms|GB|MB|TB|RPM|TFLOPs|%))\b")
    PROPER_PHRASE_REGEX = re.compile(r"\b([A-Z][a-zA-Z0-9_\-]+(?:\s+[A-Z][a-zA-Z0-9_\-]+){0,3})\b")

    STOP_ENTITIES: Set[str] = {
        "The", "This", "That", "These", "Those", "When", "Where", "What",
        "How", "Why", "However", "Therefore", "Furthermore", "In", "On", "For",
    }

    def __init__(self, merge_similarity_threshold: float = 0.82, embedding_dim: int = 64) -> None:
        self.merge_threshold = merge_similarity_threshold
        self.embedding_dim = embedding_dim

    def extract_entities(self, text: str) -> List[ExtractedEntity]:
        if not text or not text.strip():
            return []

        raw_mentions: List[Tuple[str, str, str, Tuple[int, int]]] = []
        text_len = max(1, len(text))

        # 1. Domain & URL mentions
        for match in self.DOMAIN_REGEX.finditer(text):
            surf = match.group(0)
            canon, etype = self.KNOWN_TECH_GAZETTEER.get(surf.lower(), (surf.lower(), "DOMAIN"))
            raw_mentions.append((canon, surf, etype, match.span()))

        # 2. Known Gazetteer Technology & Organization mentions
        for token_match in re.finditer(r"\b[A-Za-z0-9_.\-]+\b", text):
            surf = token_match.group(0)
            low = surf.lower().strip(".,;:")
            if low in self.KNOWN_TECH_GAZETTEER:
                canon, etype = self.KNOWN_TECH_GAZETTEER[low]
                raw_mentions.append((canon, surf, etype, token_match.span()))

        # 3. Quantitative Metrics & Versions
        for match in self.VERSION_METRIC_REGEX.finditer(text):
            surf = match.group(0).strip()
            raw_mentions.append((surf, surf, "METRIC", match.span()))

        # 4. Capitalized Proper Noun Phrases (Person / Organization / Concept)
        for match in self.PROPER_PHRASE_REGEX.finditer(text):
            surf = match.group(1).strip()
            if surf in self.STOP_ENTITIES or len(surf) < 2:
                continue
            low = surf.lower()
            if low in self.KNOWN_TECH_GAZETTEER:
                continue
            etype = self._classify_proper_phrase(surf, text)
            raw_mentions.append((surf, surf, etype, match.span()))

        # 5. Consolidate & Link coreferent entities via 3-gram Jaccard similarity
        consolidated: Dict[str, ExtractedEntity] = {}
        for canon, surf, etype, span in raw_mentions:
            matched_key = self._find_matching_entity_key(canon, etype, consolidated)
            if matched_key is None:
                eid = self._make_entity_id(canon, etype)
                consolidated[eid] = ExtractedEntity(
                    entity_id=eid,
                    canonical_name=canon,
                    surface_forms=[surf],
                    entity_type=etype,
                    salience_score=0.0,
                    mention_count=1,
                    char_spans=[span],
                    aliases=[surf] if surf != canon else [],
                )
            else:
                ent = consolidated[matched_key]
                ent.mention_count += 1
                if surf not in ent.surface_forms:
                    ent.surface_forms.append(surf)
                if surf != ent.canonical_name and surf not in ent.aliases:
                    ent.aliases.append(surf)
                ent.char_spans.append(span)

        # 6. Compute salience (position boost + frequency + type weight) and embeddings
        total_mentions = sum(e.mention_count for e in consolidated.values()) or 1
        results: List[ExtractedEntity] = []
        for ent in consolidated.values():
            first_pos = ent.char_spans[0][0] if ent.char_spans else text_len
            early_position_bonus = 1.0 - min(0.5, (first_pos / float(text_len)) * 0.5)
            freq_ratio = ent.mention_count / float(total_mentions)
            type_weight = 1.15 if ent.entity_type in {"TECHNOLOGY", "ORGANIZATION", "PERSON"} else 0.90

            salience = min(1.0, (0.45 * early_position_bonus + 0.55 * min(1.0, freq_ratio * 3.0)) * type_weight)
            ent.salience_score = round(salience, 4)
            ent.embedding = self.compute_entity_embedding(
                f"{ent.canonical_name} {ent.entity_type} {' '.join(ent.aliases)}",
                self.embedding_dim,
            )
            results.append(ent)

        results.sort(key=lambda e: (e.salience_score, e.mention_count), reverse=True)
        return results

    def _find_matching_entity_key(
        self,
        candidate_name: str,
        candidate_type: str,
        existing: Dict[str, ExtractedEntity],
    ) -> Optional[str]:
        direct_id = self._make_entity_id(candidate_name, candidate_type)
        if direct_id in existing:
            return direct_id

        for eid, ent in existing.items():
            if ent.entity_type != candidate_type:
                continue
            sim = self.char_ngram_jaccard(candidate_name, ent.canonical_name, n=3)
            if sim >= self.merge_threshold:
                return eid
        return None

    @staticmethod
    def _classify_proper_phrase(phrase: str, context: str) -> str:
        words = phrase.split()
        if any(w in {"Inc", "Corp", "Hub", "Labs", "Systems", "Cloud", "Technologies", "University"} for w in words):
            return "ORGANIZATION"
        if len(words) == 2 and all(w[0].isupper() and w[1:].islower() for w in words if len(w) > 1):
            if re.search(rf"\b(?:by|founder|author|engineer|developer|owner)\b.*?\b{re.escape(phrase)}\b", context, re.IGNORECASE):
                return "PERSON"
        return "CONCEPT"

    @staticmethod
    def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
        s1 = f"  {a.lower().strip()}  "
        s2 = f"  {b.lower().strip()}  "
        ng1 = {s1[i : i + n] for i in range(max(1, len(s1) - n + 1))}
        ng2 = {s2[i : i + n] for i in range(max(1, len(s2) - n + 1))}
        union = len(ng1 | ng2)
        return round(len(ng1 & ng2) / float(union), 4) if union > 0 else 0.0

    @staticmethod
    def _make_entity_id(canonical_name: str, entity_type: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", canonical_name.lower()).strip("_")
        return f"ent_{entity_type.lower()}_{slug}"

    @staticmethod
    def compute_entity_embedding(text: str, dim: int = 64) -> List[float]:
        vec = [0.0] * dim
        tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_.]+", text)]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]
