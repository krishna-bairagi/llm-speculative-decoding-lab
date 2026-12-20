"""Tests for sampling, logit filtering, and lossless speculative rejection sampling."""

from __future__ import annotations

import numpy as np
import pytest

from specdecode.sampling import (
    SamplingConfig,
    logits_to_probs,
    residual_distribution,
    softmax_with_temperature,
    speculative_rejection_sample,
    to_numpy,
    top_k_top_p_filter,
    verify_distributional_equivalence,
)


class TestSoftmaxAndFiltering:
    def test_softmax_numerical_stability_large_logits(self) -> None:
        logits = np.array([1e6, 1e6 + 1.0, 1e6 - 2.0])
        probs = softmax_with_temperature(logits, temperature=1.0)
        assert np.all(np.isfinite(probs))
        assert np.isclose(np.sum(probs), 1.0)
        expected = np.exp([0.0, 1.0, -2.0])
        expected /= expected.sum()
        np.testing.assert_allclose(probs, expected, rtol=1e-12, atol=1e-12)

    def test_softmax_zero_temperature_greedy(self) -> None:
        logits = np.array([-1.0, 3.5, 3.5, 0.2])
        probs = softmax_with_temperature(logits, temperature=0.0)
        np.testing.assert_array_equal(probs, np.array([0.0, 1.0, 0.0, 0.0]))

    def test_softmax_batched_and_errors(self) -> None:
        logits = np.array([[1.0, 2.0, 3.0], [-5.0, -5.0, -5.0]])
        probs = softmax_with_temperature(logits, temperature=0.5, axis=-1)
        assert probs.shape == (2, 3)
        np.testing.assert_allclose(probs.sum(axis=-1), [1.0, 1.0])
        np.testing.assert_allclose(probs[1], [1 / 3, 1 / 3, 1 / 3])

        with pytest.raises(ValueError, match="non-negative"):
            softmax_with_temperature(logits, temperature=-0.1)
        with pytest.raises(ValueError, match="-inf"):
            softmax_with_temperature(np.array([-np.inf, -np.inf]))

    def test_top_k_exact_cardinality_with_ties(self) -> None:
        logits = np.array([1.0, 5.0, 5.0, 5.0, 2.0])
        filtered = top_k_top_p_filter(logits, top_k=2)
        finite_count = int(np.sum(np.isfinite(filtered)))
        assert finite_count == 2
        probs = softmax_with_temperature(filtered)
        assert np.isclose(probs.sum(), 1.0)

    def test_top_p_keeps_boundary_token_and_min_tokens(self) -> None:
        # Probs roughly [0.5, 0.3, 0.15, 0.05]
        probs_in = np.array([0.5, 0.3, 0.15, 0.05])
        logits = np.log(probs_in)
        # top_p=0.6 should keep token 0 (0.5) AND boundary token 1 (cum 0.8 >= 0.6).
        filtered = top_k_top_p_filter(logits, top_p=0.6)
        assert np.isfinite(filtered[0]) and np.isfinite(filtered[1])
        assert np.isneginf(filtered[2]) and np.isneginf(filtered[3])

        # min_tokens_to_keep overrides narrow top_p
        filtered_min = top_k_top_p_filter(logits, top_p=0.1, min_tokens_to_keep=3)
        assert int(np.sum(np.isfinite(filtered_min))) == 3

    def test_combined_top_k_top_p_batched(self) -> None:
        logits = np.array([[4.0, 3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
        probs = logits_to_probs(logits, SamplingConfig(temperature=0.8, top_k=3, top_p=0.9))
        assert probs.shape == (2, 5)
        np.testing.assert_allclose(probs.sum(axis=-1), [1.0, 1.0])
        assert probs[0, 4] == 0.0 and probs[1, 0] == 0.0

    def test_filter_validation_errors(self) -> None:
        logits = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="top_k"):
            top_k_top_p_filter(logits, top_k=-1)
        with pytest.raises(ValueError, match="top_p"):
            top_k_top_p_filter(logits, top_p=0.0)
        with pytest.raises(ValueError, match="top_p"):
            top_k_top_p_filter(logits, top_p=1.2)
        with pytest.raises(ValueError, match="min_tokens_to_keep"):
            top_k_top_p_filter(logits, min_tokens_to_keep=0)


class TestSpeculativeRejectionSampling:
    def test_residual_distribution_identical_and_disjoint(self) -> None:
        p = np.array([0.2, 0.5, 0.3])
        # Identical distributions fall back safely to normalized p without NaN.
        res_same = residual_distribution(p, p)
        np.testing.assert_allclose(res_same, p)

        # Disjoint support -> residual equals p identically.
        p_dis = np.array([0.4, 0.6, 0.0, 0.0])
        q_dis = np.array([0.0, 0.0, 0.3, 0.7])
        res_dis = residual_distribution(p_dis, q_dis)
        np.testing.assert_allclose(res_dis, p_dis)

    def test_identical_p_and_q_always_accepts_all_gamma(self) -> None:
        rng = np.random.default_rng(7)
        p = np.array([0.1, 0.4, 0.3, 0.2])
        gamma = 5
        draft_probs = np.tile(p, (gamma, 1))
        target_probs = np.tile(p, (gamma + 1, 1))

        for _ in range(100):
            draft_tokens = rng.choice(4, size=gamma, p=p).tolist()
            res = speculative_rejection_sample(draft_tokens, draft_probs, target_probs, rng=rng)
            assert res.all_accepted is True
            assert res.num_accepted == gamma
            assert res.accepted_tokens == draft_tokens
            assert len(res.emitted_tokens) == gamma + 1
            assert all(np.isclose(a, 1.0) for a in res.acceptance_probs)

    def test_disjoint_support_zero_acceptance(self) -> None:
        rng = np.random.default_rng(11)
        p = np.array([0.5, 0.5, 0.0, 0.0])
        q = np.array([0.0, 0.0, 0.4, 0.6])
        gamma = 4
        draft_probs = np.tile(q, (gamma, 1))
        target_probs = np.tile(p, (gamma + 1, 1))

        for _ in range(50):
            draft_tokens = [2, 3, 2, 3]
            res = speculative_rejection_sample(draft_tokens, draft_probs, target_probs, rng=rng)
            assert res.all_accepted is False
            assert res.num_accepted == 0
            assert res.bonus_token in (0, 1)
            assert res.acceptance_probs == [0.0]

    def test_q_zero_edge_cases(self) -> None:
        rng = np.random.default_rng(19)
        # Case A: q(x) == 0 and p(x) > 0 -> accept with prob 1.0
        p = np.array([0.7, 0.3, 0.0])
        q = np.array([0.0, 0.5, 0.5])
        res_accept = speculative_rejection_sample(
            draft_tokens=[0],
            draft_probs=q[None, :],
            target_probs=np.vstack([p, p]),
            rng=rng,
        )
        assert res_accept.all_accepted is True
        assert res_accept.accepted_tokens == [0]
        assert res_accept.acceptance_probs == [1.0]

        # Case B: q(x) == 0 and p(x) == 0 -> reject with prob 0.0, sample from residual
        p2 = np.array([0.6, 0.4, 0.0])
        q2 = np.array([0.3, 0.7, 0.0])
        res_reject = speculative_rejection_sample(
            draft_tokens=[2],
            draft_probs=q2[None, :],
            target_probs=np.vstack([p2, p2]),
            rng=rng,
        )
        assert res_reject.all_accepted is False
        assert res_reject.num_accepted == 0
        assert res_reject.bonus_token == 0  # Only token where p2 - q2 > 0
        assert res_reject.acceptance_probs == [0.0]

    def test_gamma_zero_and_greedy_mode(self) -> None:
        p0 = np.array([0.1, 0.8, 0.1])
        p1 = np.array([0.7, 0.2, 0.1])
        p2 = np.array([0.05, 0.05, 0.9])

        # gamma == 0
        res0 = speculative_rejection_sample([], np.empty((0, 3)), p0[None, :], greedy=True)
        assert res0.all_accepted is True
        assert res0.accepted_tokens == []
        assert res0.bonus_token == 1

        # Greedy full accept
        q_dummy = np.tile(np.array([1 / 3, 1 / 3, 1 / 3]), (2, 1))
        res_full = speculative_rejection_sample(
            [1, 0], q_dummy, np.vstack([p0, p1, p2]), greedy=True
        )
        assert res_full.all_accepted is True
        assert res_full.emitted_tokens == [1, 0, 2]

        # Greedy partial reject at index 1
        res_part = speculative_rejection_sample(
            [1, 2], q_dummy, np.vstack([p0, p1, p2]), greedy=True
        )
        assert res_part.all_accepted is False
        assert res_part.emitted_tokens == [1, 0]

    @pytest.mark.parametrize(
        ("p", "q"),
        [
            ([0.45, 0.25, 0.15, 0.10, 0.05], [0.20, 0.20, 0.20, 0.20, 0.20]),
            ([0.05, 0.05, 0.10, 0.30, 0.50], [0.50, 0.30, 0.10, 0.05, 0.05]),
            ([0.35, 0.35, 0.20, 0.10, 0.00], [0.00, 0.25, 0.25, 0.25, 0.25]),
            ([0.02, 0.03, 0.05, 0.10, 0.20, 0.60], [0.15, 0.15, 0.15, 0.15, 0.20, 0.20]),
        ],
    )
    def test_statistical_lossless_distributional_equivalence(
        self,
        p: list[float],
        q: list[float],
    ) -> None:
        """Prove speculative rejection sampling matches exact target distribution p."""
        report = verify_distributional_equivalence(
            p=p,
            q=q,
            num_samples=60_000,
            seed=2025,
            tvd_threshold=0.01,
            p_value_threshold=0.01,
        )
        assert report.passed, (
            f"Lossless check failed: TVD={report.total_variation_distance:.5f}, "
            f"chi2_p={report.chi_square_p_value:.4f}"
        )
        assert report.total_variation_distance < 0.01
        assert report.chi_square_p_value > 0.01
        # Leviathan et al. identity: E[accept] = sum(min(p, q)) = 1 - TVD(p, q)
        assert abs(report.empirical_acceptance_rate - report.theoretical_acceptance_rate) < 0.01

    def test_optional_torch_tensor_interop(self) -> None:
        torch = pytest.importorskip("torch")
        logits = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        probs = softmax_with_temperature(logits, temperature=1.0)
        assert isinstance(probs, np.ndarray)
        assert np.isclose(probs.sum(), 1.0)
        arr = to_numpy(logits)
        np.testing.assert_allclose(arr, [1.0, 2.0, 3.0])
