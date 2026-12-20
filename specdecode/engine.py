"""Speculative decoding engine, adaptive gamma controller, and lightweight causal LMs.

Provides pluggable ``CausalLM`` interfaces, CPU-fast NumPy neural & n-gram language models,
an optional PyTorch ``nn.Module`` adapter, an EMA-based adaptive speculation length (``gamma``)
controller, KV-cache rollback integration, and full latency/acceptance telemetry.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from specdecode.kv_cache import PagedKVCacheManager
from specdecode.sampling import (
    SamplingConfig,
    logits_to_probs,
    sample_categorical,
    speculative_rejection_sample,
    to_numpy,
)
from specdecode.tree import TokenTree, verify_tree_greedy, verify_tree_stochastic


class CausalLM(ABC):
    """Abstract interface for both draft and target autoregressive language models."""

    vocab_size: int
    step_latency_ms: float

    @abstractmethod
    def forward_next(self, token_ids: Sequence[int]) -> np.ndarray:
        """Return next-token logits of shape ``(vocab_size,)`` given prefix ``token_ids``."""

    def forward_batch(
        self,
        prefix: Sequence[int],
        candidate_tokens: Sequence[int],
    ) -> np.ndarray:
        """Evaluate ``len(candidate_tokens) + 1`` next-token distributions in one verification pass.

        Row ``i`` corresponds to logits conditioned on ``list(prefix) + list(candidate_tokens[:i])``.
        """
        base = list(prefix)
        out = np.empty((len(candidate_tokens) + 1, self.vocab_size), dtype=np.float64)
        out[0] = self.forward_next(base)
        running = list(base)
        for i, tok in enumerate(candidate_tokens):
            running.append(int(tok))
            out[i + 1] = self.forward_next(running)
        return out

    def forward_tree(self, prefix: Sequence[int], tree: TokenTree) -> np.ndarray:
        """Evaluate next-token logits for every node in ``tree.flatten()``.

        Returns an array of shape ``(len(tree), vocab_size)`` aligned with ``tree.flatten()``.
        """
        flat = tree.flatten()
        # Prefix ends with root token; strip trailing root if already present to avoid duplication.
        base = list(prefix)
        if base and base[-1] == tree.root.token_id:
            base = base[:-1]
        out = np.empty((flat.num_nodes, self.vocab_size), dtype=np.float64)
        for flat_idx, orig_id in enumerate(flat.flat_to_orig):
            path_tokens = tree.token_path(orig_id)
            out[flat_idx] = self.forward_next([*base, *path_tokens])
        return out


class LinearLM(CausalLM):
    """Lightweight deterministic neural next-token model implemented in pure NumPy.

    Combines learned token embeddings, exponentially decayed positional context aggregation,
    a non-linear tanh residual MLP block, and a language-model projection head. Supports
    deriving realistic quantized/distilled draft variants via ``create_draft_variant``.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        context_window: int = 16,
        seed: int = 0,
        step_latency_ms: float = 10.0,
        sharpness: float = 2.5,
    ) -> None:
        if vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_window = context_window
        self.step_latency_ms = float(step_latency_ms)
        self.sharpness = float(sharpness)

        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.embeddings = rng.normal(0.0, scale, size=(vocab_size, d_model))
        self.w_proj = rng.normal(0.0, scale, size=(d_model, d_model))
        self.lm_head = rng.normal(0.0, scale, size=(d_model, vocab_size))
        self.bias = rng.normal(0.0, 0.25, size=(vocab_size,))
        # Bigram affinity gives realistic peaked token transitions.
        self.bigram = rng.normal(0.0, 0.9, size=(vocab_size, vocab_size))

    def create_draft_variant(
        self,
        noise_std: float = 0.15,
        step_latency_ms: float = 0.8,
        seed: int = 123,
    ) -> LinearLM:
        """Create a faster, slightly perturbed draft model mimicking distillation/quantization."""
        draft = LinearLM(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            context_window=self.context_window,
            seed=seed,
            step_latency_ms=step_latency_ms,
            sharpness=self.sharpness,
        )
        rng = np.random.default_rng(seed)
        draft.embeddings = self.embeddings + rng.normal(0.0, noise_std, size=self.embeddings.shape)
        draft.w_proj = self.w_proj + rng.normal(0.0, noise_std, size=self.w_proj.shape)
        draft.lm_head = self.lm_head + rng.normal(0.0, noise_std, size=self.lm_head.shape)
        draft.bias = self.bias + rng.normal(0.0, noise_std, size=self.bias.shape)
        draft.bigram = self.bigram + rng.normal(0.0, noise_std, size=self.bigram.shape)
        return draft

    def forward_next(self, token_ids: Sequence[int]) -> np.ndarray:
        if not token_ids:
            return self.bias.copy()
        window = [int(t) % self.vocab_size for t in token_ids[-self.context_window :]]
        embs = self.embeddings[window]  # (W, D)
        positions = np.arange(len(window), dtype=np.float64)
        weights = np.exp(0.35 * (positions - (len(window) - 1)))
        weights /= np.sum(weights)
        ctx = weights @ embs  # (D,)
        hidden = np.tanh(ctx @ self.w_proj) + ctx
        logits = (hidden @ self.lm_head + self.bigram[window[-1]] + self.bias) * self.sharpness
        return logits


class NGramDraftModel(CausalLM):
    """Prompt-adaptive N-gram / suffix-matching draft model (Prompt Lookup Decoding style).

    Builds empirical transition tables directly from the running context (plus optional
    corpus sequences) and backs off from order ``max_n`` down to unigrams with Laplace
    smoothing. Ideal for code editing, RAG summarization, and repetitive structured outputs.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        max_n: int = 3,
        smoothing: float = 0.05,
        confidence_scale: float = 4.0,
        step_latency_ms: float = 0.2,
    ) -> None:
        if vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
        if max_n < 1:
            raise ValueError(f"max_n must be >= 1, got {max_n}")
        self.vocab_size = vocab_size
        self.max_n = max_n
        self.smoothing = float(smoothing)
        self.confidence_scale = float(confidence_scale)
        self.step_latency_ms = float(step_latency_ms)
        self._corpus_counts: dict[tuple[int, ...], dict[int, float]] = defaultdict(
            lambda: defaultdict(float)
        )

    def fit_sequences(self, sequences: Sequence[Sequence[int]]) -> None:
        """Ingest background corpus sequences into the persistent n-gram lookup table."""
        for seq in sequences:
            tokens = [int(t) % self.vocab_size for t in seq]
            for i in range(1, len(tokens)):
                nxt = tokens[i]
                for order in range(1, min(self.max_n, i) + 1):
                    ctx = tuple(tokens[i - order : i])
                    self._corpus_counts[ctx][nxt] += 1.0

    def forward_next(self, token_ids: Sequence[int]) -> np.ndarray:
        tokens = [int(t) % self.vocab_size for t in token_ids]
        counts = np.full(self.vocab_size, self.smoothing, dtype=np.float64)

        # Back off from longest matching suffix down to order 1.
        for order in range(min(self.max_n, len(tokens)), 0, -1):
            suffix = tuple(tokens[-order:])
            matched = False

            # Check online prompt/context matches first (recency weighted).
            for i in range(order, len(tokens)):
                if tuple(tokens[i - order : i]) == suffix:
                    counts[tokens[i]] += 2.0 * order
                    matched = True

            # Add persistent corpus matches if fitted.
            if suffix in self._corpus_counts:
                for tok, cnt in self._corpus_counts[suffix].items():
                    counts[tok] += cnt * order
                    matched = True

            if matched:
                break

        probs = counts / np.sum(counts)
        return np.log(np.maximum(probs, 1e-12)) * self.confidence_scale


class TorchCausalLMAdapter(CausalLM):
    """Adapter wrapping any PyTorch ``torch.nn.Module`` causal LM for ``SpeculativeDecoder``.

    Accepts models returning either raw logits tensors of shape ``(B, T, V)`` or
    HuggingFace-style output objects exposing a ``.logits`` attribute.
    """

    def __init__(
        self,
        model: Any,
        vocab_size: int,
        device: str = "cpu",
        step_latency_ms: float = 10.0,
    ) -> None:
        import torch

        self._torch = torch
        self.model = model
        self.vocab_size = int(vocab_size)
        self.device = device
        self.step_latency_ms = float(step_latency_ms)

    def _run_logits(self, token_ids: Sequence[int]) -> np.ndarray:
        torch = self._torch
        input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        return to_numpy(logits[0], dtype=np.float64)

    def forward_next(self, token_ids: Sequence[int]) -> np.ndarray:
        all_logits = self._run_logits(token_ids)
        return all_logits[-1]

    def forward_batch(
        self,
        prefix: Sequence[int],
        candidate_tokens: Sequence[int],
    ) -> np.ndarray:
        seq = [*prefix, *candidate_tokens]
        all_logits = self._run_logits(seq)
        start = len(prefix) - 1
        return all_logits[start : start + len(candidate_tokens) + 1]


def _expected_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Leviathan et al. (2023) expected speedup S(alpha, gamma, c)."""
    if gamma <= 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-9:
        expected_tokens = float(gamma + 1)
    else:
        expected_tokens = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
    return expected_tokens / (gamma * cost_ratio + 1.0)


class AdaptiveGammaController:
    """Dynamically adjusts speculation length ``gamma`` via EMA of empirical acceptance rate.

    Supports two control policies:
      - ``policy="optimal"``: selects ``gamma`` in ``[min_gamma, max_gamma]`` maximizing
        the Leviathan et al. analytical speedup ``(1 - alpha^(g+1)) / ((1 - alpha) * (g*c + 1))``.
      - ``policy="threshold"``: hysteresis step-up/step-down around ``high_threshold`` /
        ``low_threshold``.
    """

    def __init__(
        self,
        initial_gamma: int = 4,
        min_gamma: int = 1,
        max_gamma: int = 10,
        ema_decay: float = 0.7,
        cost_ratio: float = 0.08,
        policy: str = "optimal",
        low_threshold: float = 0.45,
        high_threshold: float = 0.80,
    ) -> None:
        if min_gamma < 1 or max_gamma < min_gamma:
            raise ValueError(f"Invalid gamma bounds: [{min_gamma}, {max_gamma}]")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")
        if policy not in ("optimal", "threshold"):
            raise ValueError(f"policy must be 'optimal' or 'threshold', got {policy!r}")

        self.gamma = max(min_gamma, min(max_gamma, int(initial_gamma)))
        self.min_gamma = int(min_gamma)
        self.max_gamma = int(max_gamma)
        self.ema_decay = float(ema_decay)
        self.cost_ratio = float(cost_ratio)
        self.policy = policy
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.alpha_ema: float | None = None

    def update(self, num_accepted: int, num_drafted: int) -> int:
        """Ingest one verification step's acceptance outcome and return updated ``gamma``."""
        if num_drafted <= 0:
            return self.gamma
        step_alpha = max(0.0, min(1.0, num_accepted / float(num_drafted)))
        if self.alpha_ema is None:
            self.alpha_ema = step_alpha
        else:
            self.alpha_ema = self.ema_decay * self.alpha_ema + (1.0 - self.ema_decay) * step_alpha

        if self.policy == "optimal":
            best_g = self.min_gamma
            best_s = -1.0
            for g in range(self.min_gamma, self.max_gamma + 1):
                s = _expected_speedup(self.alpha_ema, g, self.cost_ratio)
                if s > best_s:
                    best_s = s
                    best_g = g
            self.gamma = best_g
        else:
            if self.alpha_ema >= self.high_threshold:
                self.gamma = min(self.max_gamma, self.gamma + 1)
            elif self.alpha_ema <= self.low_threshold:
                self.gamma = max(self.min_gamma, self.gamma - 1)

        return self.gamma


@dataclass(frozen=True)
class DecodingTelemetry:
    """Exact telemetry collected over a decoding run."""

    num_steps: int
    tokens_generated: int
    total_draft_tokens: int
    total_accepted_tokens: int
    total_bonus_tokens: int
    full_accept_steps: int
    mean_acceptance_rate: float
    mean_tokens_per_step: float
    bonus_token_rate: float
    kv_rollbacks: int
    kv_tokens_rolled_back: int
    gamma_history: list[int]
    wall_time_ms: float
    simulated_time_ms: float
    simulated_baseline_time_ms: float
    simulated_speedup: float


@dataclass(frozen=True)
class GenerationResult:
    """Generated token sequence plus detailed speculative decoding telemetry."""

    prompt_tokens: list[int]
    output_tokens: list[int]
    telemetry: DecodingTelemetry

    @property
    def full_tokens(self) -> list[int]:
        return [*self.prompt_tokens, *self.output_tokens]


class SpeculativeDecoder:
    """Orchestrates speculative decoding across pluggable draft/target models and paged KV cache."""

    def __init__(
        self,
        target_model: CausalLM,
        draft_model: CausalLM,
        sampling_config: SamplingConfig | None = None,
        kv_cache: PagedKVCacheManager | None = None,
    ) -> None:
        if target_model.vocab_size != draft_model.vocab_size:
            raise ValueError(
                f"Vocabulary mismatch: target={target_model.vocab_size} vs draft={draft_model.vocab_size}"
            )
        self.target_model = target_model
        self.draft_model = draft_model
        self.sampling_config = sampling_config or SamplingConfig()
        self.kv_cache = kv_cache
        self._next_seq_id = 1

    def _synthesize_kv(
        self,
        tokens: Sequence[int],
        kv_cache: PagedKVCacheManager,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate deterministic token-keyed K/V tensors for exact KV-cache tracking."""
        t_len = len(tokens)
        shape = (kv_cache.num_layers, kv_cache.num_heads, t_len, kv_cache.head_dim)
        k = np.empty(shape, dtype=kv_cache.dtype)
        v = np.empty(shape, dtype=kv_cache.dtype)
        for idx, tok in enumerate(tokens):
            val = float(tok) + 1.0
            k[:, :, idx, :] = val
            v[:, :, idx, :] = -val
        return k, v

    def generate_autoregressive(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        greedy: bool = False,
        seed: int | None = None,
    ) -> GenerationResult:
        """Standard one-token-per-step target decoding baseline."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

        rng = np.random.default_rng(seed)
        tokens = [int(t) for t in prompt_tokens]
        generated: list[int] = []
        t0 = time.perf_counter()

        for _ in range(max_new_tokens):
            logits = self.target_model.forward_next(tokens)
            probs = logits_to_probs(logits, self.sampling_config)
            nxt = int(np.argmax(probs)) if greedy else sample_categorical(probs, rng)
            tokens.append(nxt)
            generated.append(nxt)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        sim_ms = float(len(generated)) * self.target_model.step_latency_ms

        telemetry = DecodingTelemetry(
            num_steps=len(generated),
            tokens_generated=len(generated),
            total_draft_tokens=0,
            total_accepted_tokens=0,
            total_bonus_tokens=len(generated),
            full_accept_steps=0,
            mean_acceptance_rate=0.0,
            mean_tokens_per_step=1.0 if generated else 0.0,
            bonus_token_rate=0.0,
            kv_rollbacks=0,
            kv_tokens_rolled_back=0,
            gamma_history=[],
            wall_time_ms=wall_ms,
            simulated_time_ms=sim_ms,
            simulated_baseline_time_ms=sim_ms,
            simulated_speedup=1.0,
        )
        return GenerationResult(
            prompt_tokens=[int(t) for t in prompt_tokens],
            output_tokens=generated,
            telemetry=telemetry,
        )

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        gamma: int = 4,
        adaptive_gamma: bool = False,
        gamma_controller: AdaptiveGammaController | None = None,
        greedy: bool = False,
        branching_factor: int = 1,
        seed: int | None = None,
    ) -> GenerationResult:
        """Run lossless speculative decoding (linear chain or tree-structured).

        Args:
            prompt_tokens: Initial prompt token IDs (non-empty).
            max_new_tokens: Exact number of new tokens to generate.
            gamma: Draft speculation length (tree depth when ``branching_factor > 1``).
            adaptive_gamma: If ``True``, dynamically tunes ``gamma`` using EMA acceptance rate.
            gamma_controller: Optional pre-configured ``AdaptiveGammaController``.
            greedy: If ``True``, performs exact greedy speculative verification.
            branching_factor: ``1`` for linear speculative decoding; ``>= 2`` for multi-branch
                token tree verification (Medusa/SpecInfer-style).
            seed: Optional RNG seed for reproducible sampling.
        """
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")
        if branching_factor < 1:
            raise ValueError(f"branching_factor must be >= 1, got {branching_factor}")

        rng = np.random.default_rng(seed)
        prompt = [int(t) for t in prompt_tokens]
        tokens = list(prompt)
        generated: list[int] = []

        cost_ratio = (
            self.draft_model.step_latency_ms / self.target_model.step_latency_ms
            if self.target_model.step_latency_ms > 0
            else 0.08
        )
        controller: AdaptiveGammaController | None = None
        if adaptive_gamma or gamma_controller is not None:
            controller = gamma_controller or AdaptiveGammaController(
                initial_gamma=gamma,
                cost_ratio=cost_ratio,
            )

        # Optional KV-cache lifecycle management for this sequence.
        seq_id: int | None = None
        if self.kv_cache is not None:
            seq_id = self._next_seq_id
            self._next_seq_id += 1
            cached_prefix_len = self.kv_cache.allocate_sequence(seq_id, prompt)
            uncached_prompt = prompt[cached_prefix_len:]
            if uncached_prompt:
                k_p, v_p = self._synthesize_kv(uncached_prompt, self.kv_cache)
                self.kv_cache.append_tokens(seq_id, uncached_prompt, k_p, v_p)

        num_steps = 0
        total_draft = 0
        total_accepted = 0
        total_bonus = 0
        full_accept_steps = 0
        kv_rollbacks = 0
        kv_tokens_rolled_back = 0
        gamma_history: list[int] = []
        sim_time_ms = 0.0

        t0 = time.perf_counter()

        try:
            while len(generated) < max_new_tokens:
                remaining = max_new_tokens - len(generated)
                curr_gamma = controller.gamma if controller is not None else gamma
                step_gamma = min(curr_gamma, remaining)
                gamma_history.append(step_gamma)
                num_steps += 1

                if branching_factor == 1:
                    # Standard linear speculative decoding: draft step_gamma tokens.
                    draft_tokens: list[int] = []
                    draft_probs_list: list[np.ndarray] = []
                    draft_ctx = list(tokens)

                    for _ in range(step_gamma):
                        d_logits = self.draft_model.forward_next(draft_ctx)
                        q_i = logits_to_probs(d_logits, self.sampling_config)
                        d_tok = int(np.argmax(q_i)) if greedy else sample_categorical(q_i, rng)
                        draft_tokens.append(d_tok)
                        draft_probs_list.append(q_i)
                        draft_ctx.append(d_tok)

                    # Speculatively append drafted tokens to KV cache before verification.
                    committed_len = len(tokens)
                    if self.kv_cache is not None and seq_id is not None and draft_tokens:
                        k_d, v_d = self._synthesize_kv(draft_tokens, self.kv_cache)
                        self.kv_cache.append_tokens(seq_id, draft_tokens, k_d, v_d)

                    # Parallel target verification forward pass.
                    t_logits = self.target_model.forward_batch(tokens, draft_tokens)
                    t_probs = logits_to_probs(t_logits, self.sampling_config)

                    result = speculative_rejection_sample(
                        draft_tokens=draft_tokens,
                        draft_probs=np.stack(draft_probs_list, axis=0),
                        target_probs=t_probs,
                        rng=rng,
                        greedy=greedy,
                    )

                    num_acc = result.num_accepted
                    emitted = result.emitted_tokens[:remaining]
                    all_accepted = result.all_accepted
                    total_draft += step_gamma
                    total_accepted += num_acc
                    total_bonus += 1
                    if all_accepted:
                        full_accept_steps += 1

                    # Exact KV-cache rollback on rejected draft tokens + commit bonus token.
                    if self.kv_cache is not None and seq_id is not None:
                        target_keep_len = committed_len + min(num_acc, remaining)
                        if self.kv_cache.sequence_length(seq_id) > target_keep_len:
                            rolled = self.kv_cache.rollback(seq_id, target_keep_len)
                            kv_rollbacks += 1
                            kv_tokens_rolled_back += rolled
                        # Append bonus token if within remaining budget.
                        if len(emitted) > num_acc:
                            bonus_tok = [emitted[-1]]
                            k_b, v_b = self._synthesize_kv(bonus_tok, self.kv_cache)
                            self.kv_cache.append_tokens(seq_id, bonus_tok, k_b, v_b)

                    tokens.extend(emitted)
                    generated.extend(emitted)
                    sim_time_ms += (
                        step_gamma * self.draft_model.step_latency_ms
                        + self.target_model.step_latency_ms
                    )
                    if controller is not None:
                        controller.update(num_acc, step_gamma)
                else:
                    # Tree-structured speculative decoding (branching_factor >= 2 at depth 1,
                    # greedy/sampled continuations down to step_gamma).
                    tree = self._build_draft_tree(
                        prefix=tokens,
                        depth=step_gamma,
                        branching_factor=branching_factor,
                        greedy=greedy,
                        rng=rng,
                    )
                    flat = tree.flatten(base_position=len(tokens) - 1)
                    t_logits = self.target_model.forward_tree(tokens, tree)
                    t_probs = logits_to_probs(t_logits, self.sampling_config)

                    if greedy:
                        t_res = verify_tree_greedy(tree, t_probs, flattened=flat)
                    else:
                        t_res = verify_tree_stochastic(tree, t_probs, rng=rng, flattened=flat)

                    num_acc = t_res.accepted_depth
                    emitted = t_res.emitted_tokens[:remaining]
                    total_draft += step_gamma
                    total_accepted += num_acc
                    total_bonus += 1
                    if num_acc == step_gamma:
                        full_accept_steps += 1

                    if self.kv_cache is not None and seq_id is not None and emitted:
                        k_e, v_e = self._synthesize_kv(emitted, self.kv_cache)
                        self.kv_cache.append_tokens(seq_id, emitted, k_e, v_e)

                    tokens.extend(emitted)
                    generated.extend(emitted)
                    # Tree draft cost scales with depth (parallel batched branches on GPU).
                    sim_time_ms += (
                        step_gamma * self.draft_model.step_latency_ms
                        + self.target_model.step_latency_ms
                    )
                    if controller is not None:
                        controller.update(num_acc, step_gamma)
        finally:
            if self.kv_cache is not None and seq_id is not None:
                self.kv_cache.free_sequence(seq_id)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        baseline_sim_ms = float(len(generated)) * self.target_model.step_latency_ms
        sim_speedup = baseline_sim_ms / sim_time_ms if sim_time_ms > 0.0 else 1.0

        telemetry = DecodingTelemetry(
            num_steps=num_steps,
            tokens_generated=len(generated),
            total_draft_tokens=total_draft,
            total_accepted_tokens=total_accepted,
            total_bonus_tokens=total_bonus,
            full_accept_steps=full_accept_steps,
            mean_acceptance_rate=(total_accepted / float(total_draft)) if total_draft > 0 else 0.0,
            mean_tokens_per_step=(len(generated) / float(num_steps)) if num_steps > 0 else 0.0,
            bonus_token_rate=(full_accept_steps / float(num_steps)) if num_steps > 0 else 0.0,
            kv_rollbacks=kv_rollbacks,
            kv_tokens_rolled_back=kv_tokens_rolled_back,
            gamma_history=gamma_history,
            wall_time_ms=wall_ms,
            simulated_time_ms=sim_time_ms,
            simulated_baseline_time_ms=baseline_sim_ms,
            simulated_speedup=sim_speedup,
        )
        return GenerationResult(
            prompt_tokens=prompt,
            output_tokens=generated,
            telemetry=telemetry,
        )

    def _build_draft_tree(
        self,
        prefix: Sequence[int],
        depth: int,
        branching_factor: int,
        greedy: bool,
        rng: np.random.Generator,
    ) -> TokenTree:
        """Build a width-``branching_factor`` candidate tree of height ``depth`` from draft model."""
        tree = TokenTree(root_token=prefix[-1])
        frontier: list[tuple[int, list[int]]] = [(0, list(prefix))]

        for level in range(depth):
            next_frontier: list[tuple[int, list[int]]] = []
            width = branching_factor if level == 0 else 1
            for parent_id, ctx in frontier:
                d_logits = self.draft_model.forward_next(ctx)
                q_dist = logits_to_probs(d_logits, self.sampling_config)
                if greedy:
                    top_tokens = np.argsort(-q_dist)[:width]
                    chosen = [int(t) for t in top_tokens]
                else:
                    chosen = [sample_categorical(q_dist, rng) for _ in range(width)]

                for tok in chosen:
                    child_id = tree.add_child(
                        parent_id=parent_id,
                        token_id=tok,
                        draft_prob=float(q_dist[tok]),
                        draft_dist=q_dist,
                    )
                    next_frontier.append((child_id, [*ctx, tok]))
            frontier = next_frontier

        return tree
