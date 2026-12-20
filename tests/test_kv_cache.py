"""Tests for paged KV-cache manager, prefix sharing, CoW isolation, and exact rollback."""

from __future__ import annotations

import numpy as np
import pytest

from specdecode.kv_cache import KVCacheOOMError, PagedKVCacheManager


def _make_kv(
    tokens: list[int],
    num_layers: int = 2,
    num_heads: int = 2,
    head_dim: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    t = len(tokens)
    k = np.empty((num_layers, num_heads, t, head_dim), dtype=np.float32)
    v = np.empty((num_layers, num_heads, t, head_dim), dtype=np.float32)
    for i, tok in enumerate(tokens):
        k[:, :, i, :] = float(tok) + 1.0
        v[:, :, i, :] = -(float(tok) + 1.0)
    return k, v


def _assert_accounting_invariant(mgr: PagedKVCacheManager) -> None:
    st = mgr.stats()
    assert st.allocated_blocks + st.free_blocks + st.cached_prefix_blocks == st.total_blocks


class TestPagedKVCacheManager:
    def test_append_get_kv_and_exact_rollbacks(self) -> None:
        mgr = PagedKVCacheManager(num_blocks=8, block_size=4, num_layers=2, num_heads=2, head_dim=4)
        mgr.allocate_sequence(1)

        tokens = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        k, v = _make_kv(tokens)
        mgr.append_tokens(1, tokens, k, v)
        assert mgr.sequence_length(1) == 10
        assert len(mgr.sequence_block_ids(1)) == 3
        _assert_accounting_invariant(mgr)

        k_got, v_got = mgr.get_kv(1)
        np.testing.assert_array_equal(k_got, k)
        np.testing.assert_array_equal(v_got, v)

        # Rollback inside partial tail block (10 -> 9)
        assert mgr.rollback(1, 9) == 1
        assert mgr.sequence_length(1) == 9
        k9, v9 = mgr.get_kv(1)
        np.testing.assert_array_equal(k9, k[:, :, :9, :])
        np.testing.assert_array_equal(v9, v[:, :, :9, :])

        # Verify stale slot in tail physical block was zeroed out
        tail_block = mgr._blocks[mgr.sequence_block_ids(1)[-1]]
        assert tail_block.num_filled == 1
        assert np.all(tail_block.k_data[:, :, 1:, :] == 0.0)
        assert np.all(tail_block.v_data[:, :, 1:, :] == 0.0)

        # Rollback to exact block boundary (9 -> 4), releasing blocks 1 and 2
        assert mgr.rollback(1, 4) == 5
        assert mgr.sequence_length(1) == 4
        assert len(mgr.sequence_block_ids(1)) == 1
        k4, _ = mgr.get_kv(1)
        np.testing.assert_array_equal(k4, k[:, :, :4, :])

        # Rollback into previously full block (4 -> 2)
        assert mgr.rollback(1, 2) == 2
        assert mgr.sequence_length(1) == 2
        k2, _ = mgr.get_kv(1)
        np.testing.assert_array_equal(k2, k[:, :, :2, :])

        # Rollback to 0
        assert mgr.rollback(1, 0) == 2
        assert mgr.sequence_length(1) == 0
        assert mgr.sequence_block_ids(1) == []

        st = mgr.stats()
        assert st.rollbacks == 4
        assert st.tokens_rolled_back == 10
        _assert_accounting_invariant(mgr)

        mgr.free_sequence(1)
        assert mgr.stats().allocated_blocks == 0
        _assert_accounting_invariant(mgr)

    def test_prefix_sharing_across_shared_system_prompts(self) -> None:
        mgr = PagedKVCacheManager(num_blocks=8, block_size=4, num_layers=2, num_heads=2, head_dim=4)
        system_prompt = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks

        # Sequence 1 populates the shared prefix
        assert mgr.allocate_sequence(1, system_prompt) == 0
        k_sys, v_sys = _make_kv(system_prompt)
        mgr.append_tokens(1, system_prompt, k_sys, v_sys)
        blocks_seq1 = mgr.sequence_block_ids(1)
        assert len(blocks_seq1) == 2

        # Sequence 2 arrives with same system prompt + user suffix -> instant 8-token prefix hit!
        prompt2 = [*system_prompt, 99, 100]
        cached_len = mgr.allocate_sequence(2, prompt2)
        assert cached_len == 8
        assert mgr.sequence_block_ids(2) == blocks_seq1

        k_suf, v_suf = _make_kv([99, 100])
        mgr.append_tokens(2, [99, 100], k_suf, v_suf)

        # Only 3 physical blocks allocated total (2 shared + 1 private suffix) instead of 5!
        st = mgr.stats()
        assert st.allocated_blocks == 3
        assert st.prefix_hits == 2
        assert st.prefix_hit_rate > 0.5
        _assert_accounting_invariant(mgr)

        k2, v2 = mgr.get_kv(2)
        k_exp, v_exp = _make_kv(prompt2)
        np.testing.assert_array_equal(k2, k_exp)
        np.testing.assert_array_equal(v2, v_exp)

    def test_chained_prefix_hash_prevents_false_sharing(self) -> None:
        """Identical block tokens preceded by DIFFERENT prefixes must NOT collide."""
        mgr = PagedKVCacheManager(num_blocks=8, block_size=4, num_layers=2, num_heads=2, head_dim=4)
        seq_a = [1, 1, 1, 1, 9, 9, 9, 9]
        seq_b = [2, 2, 2, 2, 9, 9, 9, 9]

        mgr.allocate_sequence(1, seq_a)
        mgr.append_tokens(1, seq_a, *_make_kv(seq_a))

        cached = mgr.allocate_sequence(2, seq_b)
        assert cached == 0
        mgr.append_tokens(2, seq_b, *_make_kv(seq_b))
        # Block 1 of seq 1 and block 1 of seq 2 must be distinct physical blocks.
        assert mgr.sequence_block_ids(1)[1] != mgr.sequence_block_ids(2)[1]

    def test_copy_on_write_isolation_on_shared_block_rollback(self) -> None:
        mgr = PagedKVCacheManager(num_blocks=8, block_size=4, num_layers=2, num_heads=2, head_dim=4)
        shared = [1, 2, 3, 4]
        mgr.allocate_sequence(1, shared)
        mgr.append_tokens(1, shared, *_make_kv(shared))

        # Seq 2 shares block 0 with Seq 1
        assert mgr.allocate_sequence(2, shared) == 4
        assert mgr.sequence_block_ids(1) == mgr.sequence_block_ids(2)

        # Seq 2 rolls back into the shared block -> must trigger CoW, leaving Seq 1 intact!
        mgr.rollback(2, 2)
        assert mgr.stats().copy_on_write_ops == 1
        assert mgr.sequence_block_ids(1) != mgr.sequence_block_ids(2)

        k1, _ = mgr.get_kv(1)
        k2, _ = mgr.get_kv(2)
        np.testing.assert_array_equal(k1, _make_kv(shared)[0])
        np.testing.assert_array_equal(k2, _make_kv([1, 2])[0])
        _assert_accounting_invariant(mgr)

    def test_lru_eviction_and_oom(self) -> None:
        mgr = PagedKVCacheManager(num_blocks=2, block_size=4, num_layers=1, num_heads=1, head_dim=2)
        # Fill 2 full blocks on seq 1, then free seq 1 -> both remain warm in evictable prefix cache
        p1 = [1, 2, 3, 4, 5, 6, 7, 8]
        mgr.allocate_sequence(1, p1)
        mgr.append_tokens(1, p1, *_make_kv(p1, 1, 1, 2))
        mgr.free_sequence(1)

        st_warm = mgr.stats()
        assert st_warm.allocated_blocks == 0
        assert st_warm.cached_prefix_blocks == 2
        _assert_accounting_invariant(mgr)

        # Seq 2 with completely new tokens forces LRU eviction of both cached prefix blocks
        p2 = [10, 11, 12, 13, 14, 15, 16, 17]
        assert mgr.allocate_sequence(2, p2) == 0
        mgr.append_tokens(2, p2, *_make_kv(p2, 1, 1, 2))
        assert mgr.stats().evictions == 2
        _assert_accounting_invariant(mgr)

        # All 2 blocks actively pinned by seq 2 -> appending 1 more token must raise OOM
        with pytest.raises(KVCacheOOMError):
            mgr.append_tokens(2, [18], *_make_kv([18], 1, 1, 2))

    def test_rollback_validation_errors(self) -> None:
        mgr = PagedKVCacheManager(num_blocks=4, block_size=4, num_layers=1, num_heads=1, head_dim=2)
        mgr.allocate_sequence(1)
        with pytest.raises(ValueError, match="target_length"):
            mgr.rollback(1, 5)
        with pytest.raises(ValueError, match="target_length"):
            mgr.rollback(1, -1)
        with pytest.raises(KeyError):
            mgr.free_sequence(999)
