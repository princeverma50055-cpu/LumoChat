from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class KGEntityNode:
    entity_id: str
    tenant_id: str
    label: str
    entity_type: str = "concept"
    importance: float = 0.80
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KGRelationEdge:
    edge_id: str
    tenant_id: str
    source_id: str
    target_id: str
    relation: str
    weight: float = 0.85
    provenance_fact_id: Optional[str] = None


class MemoryKnowledgeGraph:
    """
    Neuro-symbolic Property Knowledge Graph supporting Personalized PageRank (PPR)
    spreading activation and multi-hop relational subgraph traversal.
    """

    def __init__(self) -> None:
        self.nodes: Dict[Tuple[str, str], KGEntityNode] = {}
        self.adj_out: Dict[Tuple[str, str], List[KGRelationEdge]] = {}
        self.adj_in: Dict[Tuple[str, str], List[KGRelationEdge]] = {}

    @staticmethod
    def _norm_id(label: str) -> str:
        return "_".join(label.strip().lower().split())

    def upsert_node(
        self,
        tenant_id: str,
        label: str,
        entity_type: str = "concept",
        importance: float = 0.80,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> KGEntityNode:
        nid = self._norm_id(label)
        key = (tenant_id, nid)
        if key in self.nodes:
            node = self.nodes[key]
            node.importance = round(min(1.0, max(node.importance, importance)), 4)
            if attributes:
                node.attributes.update(attributes)
            return node

        node = KGEntityNode(
            entity_id=nid,
            tenant_id=tenant_id,
            label=label.strip(),
            entity_type=entity_type,
            importance=importance,
            attributes=attributes or {},
        )
        self.nodes[key] = node
        self.adj_out.setdefault(key, [])
        self.adj_in.setdefault(key, [])
        return node

    def upsert_triplet(
        self,
        tenant_id: str,
        subject_label: str,
        relation: str,
        object_label: str,
        weight: float = 0.85,
        provenance_fact_id: Optional[str] = None,
    ) -> KGRelationEdge:
        src_node = self.upsert_node(tenant_id, subject_label)
        dst_node = self.upsert_node(tenant_id, object_label)
        rel_norm = relation.strip().lower().replace(" ", "_")

        src_key = (tenant_id, src_node.entity_id)
        dst_key = (tenant_id, dst_node.entity_id)

        for existing in self.adj_out.get(src_key, []):
            if existing.target_id == dst_node.entity_id and existing.relation == rel_norm:
                existing.weight = round(min(1.0, existing.weight + 0.05), 4)
                return existing

        edge = KGRelationEdge(
            edge_id=f"{src_node.entity_id}__{rel_norm}__{dst_node.entity_id}",
            tenant_id=tenant_id,
            source_id=src_node.entity_id,
            target_id=dst_node.entity_id,
            relation=rel_norm,
            weight=weight,
            provenance_fact_id=provenance_fact_id,
        )
        self.adj_out.setdefault(src_key, []).append(edge)
        self.adj_in.setdefault(dst_key, []).append(edge)
        return edge

    def personalized_pagerank(
        self,
        tenant_id: str,
        seed_labels: List[str],
        damping: float = 0.85,
        iterations: int = 15,
        top_k: int = 8,
    ) -> List[Tuple[KGEntityNode, float]]:
        """Computes Personalized PageRank (PPR) from query seed entities."""
        tenant_keys = [k for k in self.nodes if k[0] == tenant_id]
        if not tenant_keys:
            return []

        seed_ids = {self._norm_id(lbl) for lbl in seed_labels}
        valid_seeds = [k for k in tenant_keys if k[1] in seed_ids]
        if not valid_seeds:
            valid_seeds = tenant_keys

        personalization: Dict[Tuple[str, str], float] = {
            k: (1.0 / len(valid_seeds) if k in valid_seeds else 0.0) for k in tenant_keys
        }
        scores: Dict[Tuple[str, str], float] = dict(personalization)

        for _ in range(iterations):
            next_scores: Dict[Tuple[str, str], float] = {
                k: (1.0 - damping) * personalization[k] for k in tenant_keys
            }
            for k in tenant_keys:
                out_edges = self.adj_out.get(k, [])
                in_edges = self.adj_in.get(k, [])
                neighbors: List[Tuple[Tuple[str, str], float]] = [
                    ((tenant_id, e.target_id), e.weight) for e in out_edges
                ] + [
                    ((tenant_id, e.source_id), e.weight * 0.7) for e in in_edges
                ]
                total_w = sum(w for _, w in neighbors)
                if total_w > 0:
                    for n_key, w in neighbors:
                        if n_key in next_scores:
                            next_scores[n_key] += damping * scores[k] * (w / total_w)
                else:
                    next_scores[k] += damping * scores[k]
            scores = next_scores

        ranked = sorted(
            ((self.nodes[k], round(sc, 4)) for k, sc in scores.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]

    def extract_ego_subgraph_triplets(
        self, tenant_id: str, seed_labels: List[str], max_hops: int = 2
    ) -> List[str]:
        visited: Set[str] = set()
        queue: deque[Tuple[str, int]] = deque()

        for lbl in seed_labels:
            nid = self._norm_id(lbl)
            if (tenant_id, nid) in self.nodes:
                queue.append((nid, 0))
                visited.add(nid)

        triplets: List[str] = []
        while queue:
            curr_id, depth = queue.popleft()
            if depth >= max_hops:
                continue

            for edge in self.adj_out.get((tenant_id, curr_id), []):
                src_label = self.nodes[(tenant_id, edge.source_id)].label
                dst_label = self.nodes[(tenant_id, edge.target_id)].label
                stmt = f"({src_label}) --[{edge.relation}]--> ({dst_label})"
                if stmt not in triplets:
                    triplets.append(stmt)
                if edge.target_id not in visited:
                    visited.add(edge.target_id)
                    queue.append((edge.target_id, depth + 1))

        return triplets
