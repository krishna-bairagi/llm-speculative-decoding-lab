"""Tests for SpeculativeDecoder, AdaptiveGammaController, LinearLM, NGramDraftModel, and Torch adapter."""

from __future__ import annotations

import numpy as np
import pytest

from specdecode.engine import (
    AdaptiveGammaController,
    LinearLM,
    NGramDraftModel,
    SpeculativeDecoder,
    TorchCausalLMAdapter,
)
from specdecode.kv_cache import PagedKVCacheManager
from specdecode.sampling import SamplingConfig


class TestSpeculativeDecoderEndToEnd:
    def test_exact_greedy_equivalence_ar_vs_linear_vs_tree(self) -> None:
        """Greedy autoregressive, linear speculative, and tree speculative MUST match token-for-token."""
        target = LinearLM(vocab_size=48, d_model=24, seed=10, step_latency_ms=10.0)
        draft = target.create_draft_variant(noise_std=0.14, step_latency_ms=0.6, seed=11)
        kv = PagedKVCacheManager(num_blocks=64, block_size=8, num_layers=2, num_heads=2, head_dim=4)
        decoder = SpeculativeDecoder(
            target_model=target,
            draft_model=draft,
            sampling_config=SamplingConfig(temperature=1.0),
            kv_cache=kv,
        )
        prompt = [2, 7, 15, 29, 3, 18, 41, 6]

        ar = decoder.generate_autoregressive(prompt, max_new_tokens=40, greedy=True)
        lin = decoder.generate(prompt, max_new_tokens=40, gamma=4, greedy=True)
        tree = decoder.generate(prompt, max_new_tokens=40, gamma=4, branching_factor=2, greedy=True)

        assert lin.output_tokens == ar.output_tokens
        assert tree.output_tokens == ar.output_tokens
        assert len(lin.output_tokens) == 40
        assert lin.telemetry.num_steps < ar.telemetry.num_steps
        assert lin.telemetry.simulated_speedup > 1.2
        assert tree.telemetry.mean_tokens_per_step >= lin.telemetry.mean_tokens_per_step - 0.5
        # Verify KV cache released all sequences cleanly & cached shared prompt prefix!
        st = kv.stats()
        assert st.allocated_blocks == 0
        assert st.prefix_hits >= 1

    def test_identical_draft_and_target_achieves_100_percent_acceptance(self) -> None:
        model = LinearLM(vocab_size=32, d_model=16, seed=3, step_latency_ms=10.0)
        draft = LinearLM(vocab_size=32, d_model=16, seed=3, step_latency_ms=0.5)
        decoder = SpeculativeDecoder(target_model=model, draft_model=draft)

        res = decoder.generate(
            prompt_tokens=[1, 2, 3, 4],
            max_new_tokens=25,
            gamma=4,
            greedy=False,
            seed=99,
        )
        assert len(res.output_tokens) == 25
        assert np.isclose(res.telemetry.mean_acceptance_rate, 1.0)
        assert np.isclose(res.telemetry.bonus_token_rate, 1.0)
        assert res.telemetry.num_steps == 5  # 5 steps * (4 + 1) = 25 tokens
        assert res.telemetry.simulated_speedup > 4.0

    def test_stochastic_speculative_matches_target_next_token_distribution(self) -> None:
        """Verify end-to-end SpeculativeDecoder stochastic output matches target marginal p."""
        target = LinearLM(vocab_size=8, d_model=12, seed=5, sharpness=1.2)
        draft = target.create_draft_variant(noise_std=0.35, seed=6)
        cfg = SamplingConfig(temperature=1.0)
        decoder = SpeculativeDecoder(target_model=target, draft_model=draft, sampling_config=cfg)

        prompt = [0, 3, 5, 2]
        exact_logits = target.forward_next(prompt)
        exact_probs = np.exp(exact_logits - np.max(exact_logits))
        exact_probs /= exact_probs.sum()

        n_trials = 4_000
        counts = np.zeros(8, dtype=np.float64)
        for i in range(n_trials):
            res = decoder.generate(prompt, max_new_tokens=1, gamma=1, greedy=False, seed=10_000 + i)
            counts[res.output_tokens[0]] += 1.0

        emp = counts / float(n_trials)
        tvd = 0.5 * float(np.sum(np.abs(emp - exact_probs)))
        assert tvd < 0.025, f"End-to-end speculative first-token TVD too high: {tvd:.4f}"

    def test_ngram_draft_model_high_acceptance_on_repetitive_context(self) -> None:
        pattern = [1, 2, 3, 4, 5, 6]
        corpus = pattern * 6

        # Target that predicts the cyclic pattern deterministically
        class CyclicTargetLM(LinearLM):
            def forward_next(self, token_ids):
                logits = np.full(self.vocab_size, -5.0, dtype=np.float64)
                nxt = (int(token_ids[-1]) % 6) + 1
                logits[nxt] = 8.0
                return logits

        target = CyclicTargetLM(vocab_size=16, step_latency_ms=10.0)
        draft = NGramDraftModel(vocab_size=16, max_n=3, step_latency_ms=0.1)
        draft.fit_sequences([corpus])

        decoder = SpeculativeDecoder(target_model=target, draft_model=draft)
        res = decoder.generate(prompt_tokens=pattern * 2, max_new_tokens=24, gamma=4, greedy=True)
        assert res.telemetry.mean_acceptance_rate >= 0.95
        assert res.telemetry.simulated_speedup > 4.0

    def test_kv_cache_rollbacks_recorded_on_rejections(self) -> None:
        target = LinearLM(vocab_size=32, d_model=16, seed=1, step_latency_ms=10.0)
        # Uncorrelated draft guarantees frequent rejections and KV rollbacks
        draft = LinearLM(vocab_size=32, d_model=16, seed=999, step_latency_ms=0.5)
        kv = PagedKVCacheManager(num_blocks=32, block_size=4, num_layers=2, num_heads=2, head_dim=4)
        decoder = SpeculativeDecoder(target_model=target, draft_model=draft, kv_cache=kv)

        res = decoder.generate([1, 2, 3, 4], max_new_tokens=20, gamma=4, greedy=True)
        assert res.telemetry.kv_rollbacks > 0
        assert res.telemetry.kv_tokens_rolled_back > 0
        assert kv.stats().rollbacks == res.telemetry.kv_rollbacks
        assert kv.stats().allocated_blocks == 0


class TestAdaptiveGammaController:
    def test_optimal_policy_scales_gamma_with_acceptance(self) -> None:
        ctrl = AdaptiveGammaController(
            initial_gamma=4,
            min_gamma=1,
            max_gamma=10,
            ema_decay=0.5,
            cost_ratio=0.05,
            policy="optimal",
        )
        # High acceptance should push gamma upward
        for _ in range(10):
            ctrl.update(num_accepted=4, num_drafted=4)
        assert ctrl.gamma >= 7

        # Low acceptance should pull gamma down toward min_gamma
        for _ in range(15):
            ctrl.update(num_accepted=0, num_drafted=4)
        assert ctrl.gamma <= 2

    def test_threshold_policy_hysteresis_and_bounds(self) -> None:
        ctrl = AdaptiveGammaController(
            initial_gamma=3,
            min_gamma=2,
            max_gamma=6,
            ema_decay=0.0,
            policy="threshold",
            low_threshold=0.4,
            high_threshold=0.8,
        )
        assert ctrl.update(4, 4) == 4
        assert ctrl.update(4, 4) == 5
        assert ctrl.update(4, 4) == 6
        assert ctrl.update(4, 4) == 6  # clamped at max_gamma
        assert ctrl.update(2, 4) == 6  # inside deadband [0.4, 0.8] -> unchanged
        assert ctrl.update(1, 4) == 5
        assert ctrl.update(0, 4) == 4
        assert ctrl.update(0, 4) == 3
        assert ctrl.update(0, 4) == 2
        assert ctrl.update(0, 4) == 2  # clamped at min_gamma

    def test_adaptive_gamma_integration_in_decoder(self) -> None:
        target = LinearLM(vocab_size=32, d_model=16, seed=42, step_latency_ms=10.0)
        draft = target.create_draft_variant(noise_std=0.05, step_latency_ms=0.5, seed=43)
        decoder = SpeculativeDecoder(target_model=target, draft_model=draft)
        res = decoder.generate(
            prompt_tokens=[1, 4, 9, 12],
            max_new_tokens=30,
            gamma=2,
            adaptive_gamma=True,
            greedy=True,
        )
        assert len(res.output_tokens) == 30
        assert len(res.telemetry.gamma_history) == res.telemetry.num_steps
        assert max(res.telemetry.gamma_history) > 2


class TestOptionalTorchAdapter:
    def test_torch_causal_lm_adapter_end_to_end(self) -> None:
        torch = pytest.importorskip("torch")
        torch.manual_seed(0)

        class TinyTorchLM(torch.nn.Module):
            def __init__(self, vocab: int = 24, dim: int = 16) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(vocab, dim)
                self.head = torch.nn.Linear(dim, vocab)

            def forward(self, input_ids):
                x = self.emb(input_ids)
                # Causal cumulative average context
                csum = torch.cumsum(x, dim=1)
                denom = torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
                return self.head(csum / denom)

        target_mod = TinyTorchLM(vocab=24, dim=16).eval()
        target = TorchCausalLMAdapter(target_mod, vocab_size=24, step_latency_ms=10.0)
        draft = TorchCausalLMAdapter(target_mod, vocab_size=24, step_latency_ms=0.8)

        decoder = SpeculativeDecoder(target_model=target, draft_model=draft)
        ar = decoder.generate_autoregressive([1, 5, 9], max_new_tokens=15, greedy=True)
        spec = decoder.generate([1, 5, 9], max_new_tokens=15, gamma=4, greedy=True)

        assert spec.output_tokens == ar.output_tokens
        assert np.isclose(spec.telemetry.mean_acceptance_rate, 1.0)
