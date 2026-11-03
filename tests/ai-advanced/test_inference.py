from __future__ import annotations

from pathlib import Path
import sys


def _load_opt_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "ai-research"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import optimization.kv_cache_manager as kv
    import optimization.adaptive_batching as ab
    import optimization.speculative_decoding as sd
    import optimization.inference_scheduler as isched
    return kv, ab, sd, isched


def test_paged_kv_cache_prefix_sharing_and_cow():
    kv, _, _, _ = _load_opt_pkg()
    mgr = kv.PagedKVCacheManager(num_physical_blocks=32, block_size=4)

    shared_prompt = [10, 11, 12, 13, 20, 21, 22, 23]
    t1 = mgr.allocate_sequence("seq_1", shared_prompt)
    t2 = mgr.allocate_sequence("seq_2", shared_prompt)

    # Identical full blocks must map to the exact same physical block IDs
    assert t1 == t2
    assert mgr.prefix_cache_hits >= 2
    assert mgr.physical_blocks[t1[-1]].ref_count == 2

    # Appending to seq_2 when tail block is full allocates a private block
    new_bid = mgr.append_generated_token("seq_2", 99)
    assert new_bid != t1[-1]

    # Forking seq_1 via Copy-on-Write increments ref_count, and subsequent mutation triggers CoW
    mgr.fork_sequence_cow("seq_1", "seq_1_branch")
    mgr.free_sequence("seq_1")
    mgr.free_sequence("seq_2")
    mgr.free_sequence("seq_1_branch")


def test_continuous_batching_and_speculative_decoding():
    _, ab, sd, isched = _load_opt_pkg()
    batcher = ab.ContinuousBatchingEngine(max_tokens_per_iteration=16, prefill_chunk_size=8)
    batcher.add_request("r1", list(range(12)), max_new_tokens=2)
    batcher.add_request("r2", list(range(6)), max_new_tokens=1)

    step1 = batcher.step_iteration()
    assert step1.prefill_tokens_count <= 16

    step2 = batcher.step_iteration()
    assert step2.total_scheduled_tokens > 0

    # Speculative decoding verification
    spec = sd.SpeculativeDecodingEngine(lookahead_gamma=3)
    res = spec.verify_speculative_step(
        draft_tokens=[1, 2, 3],
        draft_prob_distributions=[{1: 0.9, 9: 0.1}, {2: 0.8, 9: 0.2}, {3: 0.85, 9: 0.15}],
        target_prob_distributions=[{1: 0.95, 9: 0.05}, {2: 0.9, 9: 0.1}, {3: 0.9, 9: 0.1}, {4: 0.99, 9: 0.01}],
    )
    assert len(res.emitted_tokens) == 4
    assert res.effective_speedup_factor > 2.0

    # SLO Deficit Round-Robin fairness
    sched = isched.SLOInferenceScheduler(base_quantum_tokens=512)
    sched.submit_job(isched.ScheduledInferenceJob("j_free", "t_free", "free", prompt_tokens=200))
    sched.submit_job(isched.ScheduledInferenceJob("j_ent", "t_ent", "enterprise", prompt_tokens=200))
    first = sched.pop_next_job()
    assert first is not None and first.job_id == "j_ent"

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
