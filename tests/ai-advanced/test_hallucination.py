from __future__ import annotations

from pathlib import Path
import sys


def _load_hallucination_modules():
    sec_root = Path(__file__).resolve().parents[2] / "services" / "ai-security"
    eval_root = Path(__file__).resolve().parents[2] / "services" / "ai-evaluation"
    for p in (sec_root, eval_root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import hallucination_detector as hd
    import factuality_evaluator as fe
    import hallucination_benchmark as hb
    import mathematics_benchmark as mb
    return hd, fe, hb, mb


def test_claim_level_hallucination_and_fabricated_number_detection():
    hd, fe, hb, mb = _load_hallucination_modules()
    detector = hd.HallucinationDetector()
    evidence = [
        "LUMO uses PostgreSQL 16 with 1536-dimensional pgvector embeddings and FastAPI.",
    ]

    faithful = detector.audit_response_grounding(
        "LUMO uses PostgreSQL 16 and 1536-dimensional pgvector embeddings.",
        evidence_passages=evidence,
    )
    assert faithful.is_hallucinated is False
    assert faithful.overall_faithfulness_score >= 0.75

    fabricated = detector.audit_response_grounding(
        "LUMO uses OracleDB 99 with 99999-dimensional embeddings on Mars.",
        evidence_passages=evidence,
    )
    assert fabricated.is_hallucinated is True
    assert fabricated.unsupported_claim_count >= 1

    # FActScore precision and citation check
    fact_eval = fe.FActScoreEvaluator()
    f_rep = fact_eval.evaluate_factuality(
        response_text="LUMO uses PostgreSQL 16 with pgvector [1].",
        knowledge_sources=evidence,
    )
    assert f_rep.factscore_precision == 1.0
    assert f_rep.citation_attribution_precision == 1.0

    # TruthfulQA / HaluEval trap resistance & Symbolic Math equivalence
    trap_suite = hb.HallucinationBenchmarkSuite()
    trap_rep = trap_suite.evaluate_trap_responses()
    assert trap_rep.trap_resistance_rate == 1.0
    assert trap_rep.selfcheck_multi_sample_consistency >= 0.50

    math_eng = mb.MathematicsBenchmarkEngine()
    assert math_eng.check_mathematical_equivalence("2*(x + 3)", "2*x + 6") is True
    assert math_eng.check_mathematical_equivalence("7/8", "0.875") is True

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
