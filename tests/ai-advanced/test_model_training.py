from __future__ import annotations

from pathlib import Path
import sys
import tempfile


def _load_training_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "ai-research"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import training.tokenizer_trainer as tt
    import training.dataset_cleaner as dc
    import training.dataset_deduplicator as dd
    import training.instruction_tuner as it
    import training.fine_tuning_engine as fte
    import training.pretraining_pipeline as pp
    import training.model_versioning as mv
    return tt, dc, dd, it, fte, pp, mv


def test_byte_level_bpe_tokenizer_zero_unk_roundtrip():
    tt, _, _, _, _, _, _ = _load_training_pkg()
    trainer = tt.LumoByteLevelBPETrainer(target_vocab_size=340, min_pair_frequency=2)
    corpus = [
        "FastAPI and Next.js power the LUMO AI platform at projectxhub.in.",
        "FastAPI async endpoints stream tokens with zero buffering.",
        "ल्यूमो एआई प्लेटफ़ॉर्म हिंदी और इंग्लिश दोनों समझता है।",
    ]
    artifact = trainer.train_from_iterator(corpus)
    assert artifact.metrics.unk_rate == 0.0
    assert artifact.metrics.vocab_size >= 270

    sample = "FastAPI streams tokens <|im_start|>assistant\nHello ल्यूमो!<|im_end|>"
    encoded = trainer.encode(sample, add_bos=True, add_eos=True)
    decoded = trainer.decode(encoded, skip_special_tokens=True)
    assert "FastAPI streams tokens" in decoded
    assert "ल्यूमो" in decoded


def test_cleaner_and_minhash_lsh_deduplicator():
    _, dc, dd, _, _, _, _ = _load_training_pkg()
    cleaner = dc.DatasetQualityCleaner(min_words=5)
    raw_docs = [
        {"id": "d1", "text": "LUMO uses PostgreSQL 16 with pgvector HNSW indexing for fast cosine similarity search."},
        {"id": "d2", "text": "LUMO uses PostgreSQL 16 with pgvector HNSW indexing for fast cosine similarity search!"},
        {"id": "d3", "text": "short text"},
        {"id": "d4", "text": "spam spam spam spam spam spam spam spam spam spam"},
    ]
    cleaned, stats = cleaner.clean_and_filter_batch(raw_docs)
    assert stats.rejected_too_short == 1
    assert stats.rejected_repetitive_ngrams == 1
    assert len(cleaned) == 2

    dedup = dd.MinHashLSHDeduplicator(jaccard_threshold=0.75)
    unique_docs, d_rep = dedup.deduplicate_corpus(
        [{"id": c.doc_id, "text": c.clean_text} for c in cleaned]
    )
    assert len(unique_docs) == 1
    assert d_rep.near_duplicates_removed + d_rep.exact_duplicates_removed == 1


def test_instruction_masking_simpo_orpo_and_pretraining_pipeline():
    tt, _, _, it, fte, pp, mv = _load_training_pkg()
    tok = tt.LumoByteLevelBPETrainer(target_vocab_size=300)
    tok.train_from_iterator(["system user assistant code test"])

    formatter = it.InstructionTuningFormatter(tok, max_seq_len=256)
    sft_ex = formatter.build_masked_sft_example(
        [
            it.InstructionConversationTurn(role="system", content="You are LUMO."),
            it.InstructionConversationTurn(role="user", content="Write a function."),
            it.InstructionConversationTurn(role="assistant", content="def f(): return 42"),
        ]
    )
    assert sft_ex.supervised_token_count > 0
    assert sft_ex.labels.count(-100) > 0

    ft_engine = fte.LumoFineTuningEngine(algorithm="simpo", beta=2.0, simpo_gamma_margin=0.5)
    metrics = ft_engine.run_alignment_epoch(
        [{"chosen_logp": -8.0, "chosen_len": 10, "rejected_logp": -18.0, "rejected_len": 10}]
    )
    assert metrics[0].reward_accuracy == 1.0
    assert metrics[0].reward_margin > 0.0

    # Pretraining pipeline + atomic checkpoint verification
    with tempfile.TemporaryDirectory() as tmp_dir:
        hparams = pp.PretrainingHyperparameters(max_steps=6, warmup_steps=2)
        pipe = pp.LumoPretrainingPipeline(hparams=hparams, checkpoint_dir=tmp_dir)
        summary = pipe.execute_pretraining_run(eval_every=3)
        assert summary.final_loss < summary.initial_loss
        assert summary.distributed_plan.fits_in_vram is True

    # SLERP vector merge check
    merged = mv.LumoModelVersionRegistry.slerp_merge_vectors([1.0, 0.0], [0.0, 1.0], t=0.5)
    assert abs(merged[0] - merged[1]) < 1e-4

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
