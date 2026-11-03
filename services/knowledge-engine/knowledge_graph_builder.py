from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

try:  # dual-import-guard
    from .entity_extractor import ExtractedEntity, TypedEntityExtractor
except ImportError:
    from entity_extractor import ExtractedEntity, TypedEntityExtractor
try:  # dual-import-guard
    from .relation_extractor import ExtractedRelationTriple, RelationExtractor
except ImportError:
    from relation_extractor import ExtractedRelationTriple, RelationExtractor


@dataclass
class GraphCommunitySummary:
    community_id: int
    member_entity_ids: List[str]
    member_names: List[str]
    dominant_type: str
    summary_text: str


class EnterpriseKnowledgeGraphBuilder:
    """
    Builds a multi-relational Knowledge Graph from raw documents, performs
    Label Propagation Community Detection for GraphRAG global summarization,
    and maintains adjacency indices.
    """

    def __init__(self) -> None:
        self.entity_extractor = TypedEntityExtractor()
        self.relation_extractor = RelationExtractor(self.entity_extractor)
        self.entities: Dict[str, ExtractedEntity] = {}
        self.triples: List[ExtractedRelationTriple] = []
        self.adj_out: Dict[str, List[ExtractedRelationTriple]] = defaultdict(list)
        self.adj_in: Dict[str, List[ExtractedRelationTriple]] = defaultdict(list)

    def ingest_document(self, doc_id: str, text: str) -> Dict[str, int]:
        extracted_ents = self.entity_extractor.extract_entities(text)
        for ent in extracted_ents:
            if ent.entity_id in self.entities:
                existing = self.entities[ent.entity_id]
                existing.mention_count += ent.mention_count
                existing.salience_score = round(max(existing.salience_score, ent.salience_score), 4)
                for al in ent.aliases:
                    if al not in existing.aliases:
                        existing.aliases.append(al)
            else:
                self.entities[ent.entity_id] = ent

        extracted_rels = self.relation_extractor.extract_relations(
            text=text,
            source_id=doc_id,
            pre_extracted_entities=extracted_ents,
        )
        for rel in extracted_rels:
            self.triples.append(rel)
            self.adj_out[rel.subject_id].append(rel)
            self.adj_in[rel.object_id].append(rel)

        return {
            "entities_extracted": len(extracted_ents),
            "relations_extracted": len(extracted_rels),
            "total_graph_entities": len(self.entities),
            "total_graph_triples": len(self.triples),
        }

    def detect_communities_label_propagation(
        self, max_iterations: int = 12
    ) -> List[GraphCommunitySummary]:
        """
        Unsupervised Label Propagation algorithm partitioning the Knowledge Graph
        into semantic clusters for GraphRAG community summaries.
        """
        if not self.entities:
            return []

        labels: Dict[str, int] = {
            eid: idx for idx, eid in enumerate(sorted(self.entities.keys()))
        }
        neighbors: Dict[str, Set[str]] = defaultdict(set)
        for t in self.triples:
            neighbors[t.subject_id].add(t.object_id)
            neighbors[t.object_id].add(t.subject_id)

        for _ in range(max_iterations):
            changed = False
            for eid in sorted(self.entities.keys()):
                nbrs = neighbors.get(eid)
                if not nbrs:
                    continue
                nbr_labels = [labels[n] for n in nbrs if n in labels]
                if not nbr_labels:
                    continue
                most_common_lbl = Counter(nbr_labels).most_common(1)[0][0]
                if labels[eid] != most_common_lbl:
                    labels[eid] = most_common_lbl
                    changed = True
            if not changed:
                break

        clusters: Dict[int, List[ExtractedEntity]] = defaultdict(list)
        for eid, cid in labels.items():
            clusters[cid].append(self.entities[eid])

        summaries: List[GraphCommunitySummary] = []
        for cid, members in sorted(clusters.items(), key=lambda x: len(x[1]), reverse=True):
            names = [m.canonical_name for m in members]
            types = [m.entity_type for m in members]
            dom_type = Counter(types).most_common(1)[0][0]
            member_ids = {m.entity_id for m in members}
            internal_rels = [
                f"{t.subject_name} {t.predicate} {t.object_name}"
                for t in self.triples
                if t.subject_id in member_ids and t.object_id in member_ids
            ]
            rel_preview = "; ".join(internal_rels[:4]) or "Standalone entity cluster"
            summaries.append(
                GraphCommunitySummary(
                    community_id=cid,
                    member_entity_ids=[m.entity_id for m in members],
                    member_names=names,
                    dominant_type=dom_type,
                    summary_text=f"Cluster [{dom_type}] ({', '.join(names[:5])}): {rel_preview}",
                )
            )
        return summaries
