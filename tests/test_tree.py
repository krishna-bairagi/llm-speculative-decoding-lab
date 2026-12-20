"""Tests for tree-structured speculative verification (Medusa / EAGLE / SpecInfer)."""

from __future__ import annotations

import numpy as np
import pytest

from specdecode.tree import TokenTree, verify_tree_greedy, verify_tree_stochastic


class TestTokenTreeStructure:
    def test_single_node_root_only_tree(self) -> None:
        tree = TokenTree(root_token=7)
        flat = tree.flatten(base_position=10)
        assert flat.num_nodes == 1
        assert flat.max_depth == 0
        np.testing.assert_array_equal(flat.token_ids, [7])
        np.testing.assert_array_equal(flat.parent_ids, [-1])
        np.testing.assert_array_equal(flat.position_ids, [10])
        np.testing.assert_array_equal(flat.attention_mask, [[True]])

        target_probs = np.array([[0.1, 0.7, 0.2]])
        res_g = verify_tree_greedy(tree, target_probs, flattened=flat)
        assert res_g.accepted_tokens == []
        assert res_g.bonus_token == 1
        assert res_g.emitted_tokens == [1]

        res_s = verify_tree_stochastic(
            tree, target_probs, rng=np.random.default_rng(1), flattened=flat
        )
        assert res_s.accepted_tokens == []
        assert res_s.bonus_token in (0, 1, 2)

    def test_prefix_merged_paths_and_attention_mask_invariants(self) -> None:
        # Three candidate paths sharing prefixes:
        #   root(0) -> 10 -> 20 -> 30
        #   root(0) -> 10 -> 21
        #   root(0) -> 11 -> 22
        tree = TokenTree.from_paths(
            root_token=0,
            paths=[[10, 20, 30], [10, 21], [11, 22]],
        )
        # Unique nodes: root(0), 10, 20, 30, 21, 11, 22 => 7 nodes
        assert len(tree) == 7
        assert tree.max_depth == 3

        flat = tree.flatten(base_position=5)
        n = flat.num_nodes
        mask = flat.attention_mask

        # 1. Topological ordering: parent_ids[i] < i for all i > 0
        assert flat.parent_ids[0] == -1
        for i in range(1, n):
            assert 0 <= flat.parent_ids[i] < i

        # 2. Strictly lower-triangular causality + reflexivity + root visibility
        for i in range(n):
            assert mask[i, i]
            assert mask[i, 0]
            for j in range(i + 1, n):
                assert not mask[i, j]

        # 3. Transitivity: mask[i, j] and mask[j, k] => mask[i, k]
        for i in range(n):
            for j in range(n):
                if mask[i, j]:
                    for k in range(n):
                        if mask[j, k]:
                            assert mask[i, k]

        # 4. Exact ancestor set matches path_to_node(i)
        for i in range(n):
            expected_ancestors = set(flat.path_to_node(i))
            actual_ancestors = {j for j in range(n) if mask[i, j]}
            assert actual_ancestors == expected_ancestors

        # 5. Sibling isolation & equal position_ids at same depth
        depth1_nodes = [i for i in range(n) if flat.depths[i] == 1]
        assert len(depth1_nodes) == 2
        a, b = depth1_nodes
        assert not mask[a, b] and not mask[b, a]
        assert flat.position_ids[a] == flat.position_ids[b] == 6

        # 6. Additive mask values
        add_mask = flat.additive_attention_mask()
        assert add_mask.shape == (n, n)
        assert np.all(add_mask[mask] == 0.0)
        assert np.all(np.isneginf(add_mask[~mask]))

    def test_from_chain_matches_linear_depth(self) -> None:
        dists = [np.array([0.2, 0.8, 0.0]), np.array([0.1, 0.2, 0.7])]
        tree = TokenTree.from_chain(root_token=0, draft_tokens=[1, 2], draft_dists=dists)
        flat = tree.flatten()
        assert flat.num_nodes == 3
        assert flat.max_depth == 2
        np.testing.assert_array_equal(flat.token_ids, [0, 1, 2])
        # Chain attention mask is exact lower-triangular causal matrix
        np.testing.assert_array_equal(flat.attention_mask, np.tril(np.ones((3, 3), dtype=bool)))


class TestTreeVerification:
    def test_greedy_tree_verification_selects_longest_matching_branch(self) -> None:
        # Paths: [1, 2, 3] and [1, 4, 5] and [2, 0]
        tree = TokenTree.from_paths(root_token=0, paths=[[1, 2, 3], [1, 4, 5], [2, 0]])
        flat = tree.flatten()
        vocab = 6
        target_probs = np.full((flat.num_nodes, vocab), 0.01, dtype=np.float64)

        # Force greedy path: root(0) -> 1 -> 4 -> 5 -> bonus 2
        def set_greedy(path_tokens: list[int], next_tok: int) -> None:
            for flat_idx, orig_id in enumerate(flat.flat_to_orig):
                if tree.token_path(orig_id) == path_tokens:
                    target_probs[flat_idx] = 0.01
                    target_probs[flat_idx, next_tok] = 0.95
                    return
            raise AssertionError(f"Path {path_tokens} not found")

        set_greedy([0], 1)
        set_greedy([0, 1], 4)
        set_greedy([0, 1, 4], 5)
        set_greedy([0, 1, 4, 5], 2)  # leaf bonus

        res = verify_tree_greedy(tree, target_probs, flattened=flat)
        assert res.accepted_tokens == [1, 4, 5]
        assert res.bonus_token == 2
        assert res.emitted_tokens == [1, 4, 5, 2]
        assert res.accepted_depth == 3
        assert np.isclose(res.acceptance_ratio, 1.0)

    def test_stochastic_multi_branch_tree_is_statistically_lossless(self) -> None:
        """Verify SpecInfer Theorem 4.1: multi-sibling sequential residual tree sampling equals p."""
        p = np.array([0.40, 0.25, 0.20, 0.10, 0.05], dtype=np.float64)
        q1 = np.array([0.10, 0.30, 0.30, 0.20, 0.10], dtype=np.float64)
        q2 = np.array([0.25, 0.25, 0.25, 0.15, 0.10], dtype=np.float64)
        q3 = np.array([0.60, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)
        draft_dists = [q1, q2, q3]

        rng = np.random.default_rng(1234)
        num_trials = 25_000
        counts = np.zeros(len(p), dtype=np.float64)
        accept_count = 0

        # At depth 1, 3 siblings are sampled independently from q1, q2, q3.
        for _ in range(num_trials):
            tree = TokenTree(root_token=0)
            for q_k in draft_dists:
                tok = int(rng.choice(len(p), p=q_k))
                tree.add_child(0, tok, draft_prob=float(q_k[tok]), draft_dist=q_k)
            flat = tree.flatten()
            # Target distribution at root is p; leaves don't affect depth-1 emitted token
            target_probs = np.tile(p, (flat.num_nodes, 1))
            res = verify_tree_stochastic(tree, target_probs, rng=rng, flattened=flat)
            first_token = res.emitted_tokens[0]
            counts[first_token] += 1.0
            if res.accepted_depth >= 1:
                accept_count += 1

        empirical = counts / float(num_trials)
        tvd = 0.5 * float(np.sum(np.abs(empirical - p)))
        assert tvd < 0.012, f"Multi-branch tree sampling not lossless: TVD={tvd:.5f}"
        # Multi-branch tree acceptance strictly beats single-draft q1 acceptance!
        single_q1_accept = float(np.sum(np.minimum(p, q1)))
        assert (accept_count / float(num_trials)) > single_q1_accept + 0.15

    def test_stochastic_scalar_draft_prob_fallback(self) -> None:
        tree = TokenTree.from_paths(
            root_token=0, paths=[[1, 2], [2, 1]], path_probs=[[0.6, 0.7], [0.4, 0.5]]
        )
        flat = tree.flatten()
        target_probs = np.tile(np.array([0.1, 0.6, 0.3]), (flat.num_nodes, 1))
        res = verify_tree_stochastic(
            tree, target_probs, rng=np.random.default_rng(9), flattened=flat
        )
        assert len(res.emitted_tokens) >= 1
        assert all(0 <= t < 3 for t in res.emitted_tokens)

    def test_invalid_inputs_raise(self) -> None:
        tree = TokenTree(root_token=0)
        with pytest.raises(ValueError, match="parent_id"):
            tree.add_child(99, 1)
        with pytest.raises(ValueError, match="shape"):
            verify_tree_greedy(tree, np.ones((2, 4)))
