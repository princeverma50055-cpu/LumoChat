from __future__ import annotations

from pathlib import Path
import sys


def _load_kg_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "knowledge-engine"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import knowledge_reasoning as kr
    import temporal_knowledge as tk
    import contradiction_detector as cd
    import relation_extractor as re_mod
    return kr, tk, cd, re_mod


def test_knowledge_engine_ingestion_hybrid_rrf_and_multi_hop():
    kr, _, _, _ = _load_kg_pkg()
    reasoner = kr.LumoKnowledgeReasoner()

    doc_text = (
        "LUMO Platform uses FastAPI and PostgreSQL. "
        "FastAPI integrates pgvector for vector search. "
        "ProjectX Hub deployed LUMO Platform on Docker."
    )
    receipt = reasoner.ingest_knowledge_document(
        tenant_id="t1",
        doc_id="official_arch_doc",
        text=doc_text,
        source_origin_url="https://docs.projectxhub.in/arch",
    )
    assert receipt["entities_upserted"] >= 3
    assert receipt["source_trust_score"] >= 0.85

    response = reasoner.reason_over_query(
        query="LUMO Platform uses FastAPI",
        top_k=3,
        max_hops=2,
        verify_as_claim=True,
    )
    assert response.fact_verification is not None
    assert response.fact_verification.status == "SUPPORTED"
    assert len(response.reranked_passages) >= 1
    assert len(response.inferred_paths) >= 1


def test_bitemporal_time_travel_and_contradiction_detector():
    _, tk, cd, re_mod = _load_kg_pkg()
    store = tk.BiTemporalKnowledgeStore()

    q1 = store.insert_temporal_quad(
        tenant_id="t1",
        subject_id="ent_lumo",
        subject_name="LUMO",
        predicate="has_primary_database",
        object_id="ent_sqlite",
        object_name="SQLite",
        valid_from=1000.0,
        close_prior_single_valued=True,
    )
    q2 = store.insert_temporal_quad(
        tenant_id="t1",
        subject_id="ent_lumo",
        subject_name="LUMO",
        predicate="has_primary_database",
        object_id="ent_postgres",
        object_name="PostgreSQL",
        valid_from=2000.0,
        close_prior_single_valued=True,
    )
    assert q1.valid_to == 2000.0
    assert q2.valid_to is None

    # Contradiction detector polarity & asymmetric cycle check
    detector = cd.KnowledgeContradictionDetector()
    triples = [
        re_mod.ExtractedRelationTriple(
            subject_id="a", subject_name="vLLM", predicate="outperforms",
            object_id="b", object_name="NaivePyTorch", is_negated=False,
        ),
        re_mod.ExtractedRelationTriple(
            subject_id="b", subject_name="NaivePyTorch", predicate="outperforms",
            object_id="a", object_name="vLLM", is_negated=False,
        ),
    ]
    conflicts = detector.scan_for_contradictions(triples)
    assert any(c.contradiction_type == "asymmetric_cycle" for c in conflicts)

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
