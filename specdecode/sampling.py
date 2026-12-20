"""Lossless speculative rejection sampling, logit filtering, and equivalence verification.

Implements exact speculative rejection sampling from Leviathan et al. (2023)
("Fast Inference from Transformers via Speculative Decoding") and Chen et al. (2023)
("Accelerating Large Language Model Decoding with Speculative Sampling"), alongside
numerically stable temperature scaling, top-k/top-p (nucleus) filtering, and statistical
distributional equivalence proofs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def to_numpy(values: Any, dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64) -> np.ndarray:
    """Convert a NumPy array, Python sequence, or PyTorch Tensor to a NumPy array.

    Supports ``torch.Tensor`` objects without requiring PyTorch as a hard dependency.
    """
    if isinstance(values, np.ndarray):
        return np.asarray(values, dtype=dtype)
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        return np.asarray(values.detach().cpu().numpy(), dtype=dtype)
    return np.asarray(values, dtype=dtype)


def softmax_with_temperature(
    logits: ArrayLike,
    temperature: float = 1.0,
    axis: int = -1,
) -> np.ndarray:
    """Compute numerically stable softmax probabilities with temperature scaling.

    Args:
        logits: Unnormalized log-probabilities of shape ``(..., vocab_size)``.
        temperature: Sampling temperature. ``0.0`` returns an exact greedy one-hot
            distribution at ``argmax``. Must be non-negative.
        axis: Axis over which to normalize.

    Returns:
        Probability array of dtype ``float64`` summing to 1 along ``axis``.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}")

    arr = to_numpy(logits, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("logits must be non-empty")

    if temperature == 0.0:
        # Handle all -inf rows explicitly
        max_vals = np.max(arr, axis=axis, keepdims=True)
        if np.any(np.isneginf(max_vals)):
            raise ValueError("Cannot compute softmax when all logits along axis are -inf")
        probs = np.zeros_like(arr, dtype=np.float64)
        idx = np.argmax(arr, axis=axis, keepdims=True)
        np.put_along_axis(probs, idx, 1.0, axis=axis)
        return probs

    scaled = arr / temperature
    max_val = np.max(scaled, axis=axis, keepdims=True)
    if np.any(np.isneginf(max_val)):
        raise ValueError("Cannot compute softmax when all logits along axis are -inf")

    shifted = scaled - max_val
    exp_vals = np.exp(shifted)
    denom = np.sum(exp_vals, axis=axis, keepdims=True)
    return exp_vals / denom


def top_k_top_p_filter(
    logits: ArrayLike,
    top_k: int = 0,
    top_p: float = 1.0,
    min_tokens_to_keep: int = 1,
) -> np.ndarray:
    """Apply top-k and/or nucleus (top-p) filtering to logits, masking filtered entries to -inf.

    Supports both 1D ``(vocab_size,)`` and batched ``(..., vocab_size)`` arrays.

    Args:
        logits: Unnormalized logits.
        top_k: Keep only the highest ``top_k`` tokens if ``top_k > 0``.
        top_p: Keep the smallest set of highest-probability tokens whose cumulative
            probability is at least ``top_p`` if ``0 < top_p < 1.0``.
        min_tokens_to_keep: Minimum number of tokens guaranteed to remain unmasked.

    Returns:
        Filtered logits array of dtype ``float64`` with masked tokens set to ``-np.inf``.
    """
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")
    if min_tokens_to_keep < 1:
        raise ValueError(f"min_tokens_to_keep must be >= 1, got {min_tokens_to_keep}")

    arr = to_numpy(logits, dtype=np.float64).copy()
    if arr.ndim == 0 or arr.shape[-1] == 0:
        raise ValueError("logits must have at least one vocabulary dimension")

    orig_shape = arr.shape
    vocab_size = orig_shape[-1]
    flat = arr.reshape(-1, vocab_size)
    min_keep = min(min_tokens_to_keep, vocab_size)

    if 0 < top_k < vocab_size:
        k = max(top_k, min_keep)
        # Sort descending so ties respect exact cardinality k deterministically.
        order = np.argsort(-flat, axis=-1, kind="mergesort")
        remove_sorted = np.zeros_like(flat, dtype=bool)
        remove_sorted[:, k:] = True
        remove_mask = np.zeros_like(flat, dtype=bool)
        np.put_along_axis(remove_mask, order, remove_sorted, axis=-1)
        flat[remove_mask] = -np.inf

    if top_p < 1.0:
        order = np.argsort(-flat, axis=-1, kind="mergesort")
        sorted_logits = np.take_along_axis(flat, order, axis=-1)
        sorted_probs = softmax_with_temperature(sorted_logits, temperature=1.0, axis=-1)
        cumulative_probs = np.cumsum(sorted_probs, axis=-1)

        # Shift right by one so the boundary token crossing top_p is kept.
        remove_sorted = cumulative_probs > top_p
        remove_sorted[:, 1:] = remove_sorted[:, :-1].copy()
        remove_sorted[:, :min_keep] = False

        remove_mask = np.zeros_like(flat, dtype=bool)
        np.put_along_axis(remove_mask, order, remove_sorted, axis=-1)
        flat[remove_mask] = -np.inf

    return flat.reshape(orig_shape)


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration for converting raw logits into normalized sampling distributions."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_tokens_to_keep: int = 1

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if self.min_tokens_to_keep < 1:
            raise ValueError(f"min_tokens_to_keep must be >= 1, got {self.min_tokens_to_keep}")


def logits_to_probs(logits: ArrayLike, config: SamplingConfig | None = None) -> np.ndarray:
    """Apply temperature, top-k, and top-p filtering to produce a valid distribution."""
    cfg = config or SamplingConfig()
    arr = to_numpy(logits, dtype=np.float64)
    if cfg.temperature == 0.0:
        return softmax_with_temperature(arr, temperature=0.0, axis=-1)
    scaled = arr / cfg.temperature
    filtered = top_k_top_p_filter(
        scaled,
        top_k=cfg.top_k,
        top_p=cfg.top_p,
        min_tokens_to_keep=cfg.min_tokens_to_keep,
    )
    return softmax_with_temperature(filtered, temperature=1.0, axis=-1)


def _validate_prob_vector(dist: np.ndarray, name: str) -> np.ndarray:
    if dist.ndim != 1 or dist.size == 0:
        raise ValueError(
            f"{name} must be a non-empty 1D probability vector, got shape {dist.shape}"
        )
    if np.any(dist < -1e-12) or np.any(~np.isfinite(dist)):
        raise ValueError(f"{name} contains negative or non-finite values")
    clipped = np.maximum(dist, 0.0)
    total = float(np.sum(clipped))
    if total <= 0.0:
        raise ValueError(f"{name} sums to zero")
    return clipped / total


def residual_distribution(
    p: ArrayLike,
    q: ArrayLike,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute the normalized residual distribution ``norm(max(0, p - q))``.

    Used to sample the correction token on rejection in lossless speculative decoding.
    If ``p`` and ``q`` are numerically identical (total positive mass ``<= eps``),
    returns normalized ``p`` safely without dividing by zero.
    """
    p_arr = _validate_prob_vector(to_numpy(p, dtype=np.float64), "p")
    q_arr = _validate_prob_vector(to_numpy(q, dtype=np.float64), "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q shape mismatch: {p_arr.shape} vs {q_arr.shape}")

    diff = np.maximum(0.0, p_arr - q_arr)
    mass = float(np.sum(diff))
    if mass <= eps:
        return p_arr.copy()
    return diff / mass


def sample_categorical(probs: ArrayLike, rng: np.random.Generator | None = None) -> int:
    """Sample a single token index from a 1D probability distribution."""
    p_arr = _validate_prob_vector(to_numpy(probs, dtype=np.float64), "probs")
    generator = rng if rng is not None else np.random.default_rng()
    cdf = np.cumsum(p_arr)
    cdf[-1] = 1.0
    u = float(generator.random())
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, p_arr.size - 1)


@dataclass(frozen=True)
class RejectionResult:
    """Outcome of a single speculative verification step over ``gamma`` draft tokens."""

    accepted_tokens: list[int]
    bonus_token: int
    all_accepted: bool
    acceptance_probs: list[float]

    @property
    def num_accepted(self) -> int:
        return len(self.accepted_tokens)

    @property
    def emitted_tokens(self) -> list[int]:
        """All committed tokens for this step (accepted draft prefix + correction/bonus token)."""
        return [*self.accepted_tokens, self.bonus_token]


def speculative_rejection_sample(
    draft_tokens: Sequence[int],
    draft_probs: ArrayLike,
    target_probs: ArrayLike,
    rng: np.random.Generator | None = None,
    greedy: bool = False,
) -> RejectionResult:
    """Execute exact lossless speculative rejection sampling (Leviathan et al. 2023).

    Args:
        draft_tokens: Sequence of ``gamma`` candidate token IDs proposed by the draft model.
        draft_probs: Array of shape ``(gamma, vocab_size)`` containing ``q_i`` for each draft step.
        target_probs: Array of shape ``(gamma + 1, vocab_size)`` containing target distributions
            ``p_0 .. p_{gamma - 1}`` for verifying each draft token and ``p_gamma`` for the
            bonus token when all draft tokens are accepted.
        rng: Optional NumPy random generator for deterministic reproducibility.
        greedy: If ``True``, performs exact greedy verification (accept iff ``x_i == argmax(p_i)``).

    Returns:
        ``RejectionResult`` containing accepted tokens, correction/bonus token, and step stats.
    """
    generator = rng if rng is not None else np.random.default_rng()
    gamma = len(draft_tokens)

    p_mat = to_numpy(target_probs, dtype=np.float64)
    if p_mat.ndim != 2 or p_mat.shape[0] != gamma + 1:
        raise ValueError(
            f"target_probs must have shape ({gamma + 1}, vocab_size), got {p_mat.shape}"
        )
    vocab_size = p_mat.shape[1]

    if gamma == 0:
        p0 = _validate_prob_vector(p_mat[0], "target_probs[0]")
        bonus = int(np.argmax(p0)) if greedy else sample_categorical(p0, generator)
        return RejectionResult(
            accepted_tokens=[],
            bonus_token=bonus,
            all_accepted=True,
            acceptance_probs=[],
        )

    q_mat = to_numpy(draft_probs, dtype=np.float64)
    if q_mat.shape != (gamma, vocab_size):
        raise ValueError(f"draft_probs must have shape ({gamma}, {vocab_size}), got {q_mat.shape}")

    accepted: list[int] = []
    acc_probs: list[float] = []

    for i in range(gamma):
        tok = int(draft_tokens[i])
        if not (0 <= tok < vocab_size):
            raise ValueError(f"draft_tokens[{i}]={tok} out of range [0, {vocab_size})")

        p_i = _validate_prob_vector(p_mat[i], f"target_probs[{i}]")
        q_i = _validate_prob_vector(q_mat[i], f"draft_probs[{i}]")

        if greedy:
            target_tok = int(np.argmax(p_i))
            if tok == target_tok:
                accepted.append(tok)
                acc_probs.append(1.0)
            else:
                acc_probs.append(0.0)
                return RejectionResult(
                    accepted_tokens=accepted,
                    bonus_token=target_tok,
                    all_accepted=False,
                    acceptance_probs=acc_probs,
                )
            continue

        px = float(p_i[tok])
        qx = float(q_i[tok])
        alpha = (1.0 if px > 0.0 else 0.0) if qx == 0.0 else min(1.0, px / qx)
        acc_probs.append(alpha)

        u = float(generator.random())
        if u < alpha:
            accepted.append(tok)
        else:
            res = residual_distribution(p_i, q_i)
            correction = sample_categorical(res, generator)
            return RejectionResult(
                accepted_tokens=accepted,
                bonus_token=correction,
                all_accepted=False,
                acceptance_probs=acc_probs,
            )

    # All gamma draft tokens accepted: sample bonus token from p_{gamma}.
    p_bonus = _validate_prob_vector(p_mat[gamma], f"target_probs[{gamma}]")
    bonus = int(np.argmax(p_bonus)) if greedy else sample_categorical(p_bonus, generator)
    return RejectionResult(
        accepted_tokens=accepted,
        bonus_token=bonus,
        all_accepted=True,
        acceptance_probs=acc_probs,
    )


def single_step_speculative_sample(
    p: ArrayLike,
    q: ArrayLike,
    rng: np.random.Generator | None = None,
) -> tuple[int, bool]:
    """Draw one token via exact speculative rejection sampling from draft ``q`` and target ``p``.

    Returns ``(token_id, was_accepted)``.
    """
    generator = rng if rng is not None else np.random.default_rng()
    p_arr = _validate_prob_vector(to_numpy(p, dtype=np.float64), "p")
    q_arr = _validate_prob_vector(to_numpy(q, dtype=np.float64), "q")
    x = sample_categorical(q_arr, generator)
    px = float(p_arr[x])
    qx = float(q_arr[x])
    alpha = (1.0 if px > 0.0 else 0.0) if qx == 0.0 else min(1.0, px / qx)
    if float(generator.random()) < alpha:
        return x, True
    res = residual_distribution(p_arr, q_arr)
    return sample_categorical(res, generator), False


def _regularized_upper_gamma(a: float, x: float) -> float:
    """Compute regularized upper incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a).

    Pure-Python numerical routine (series + Lentz continued fraction) so chi-square
    p-values require no external SciPy dependency.
    """
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0

    log_gamma_a = math.lgamma(a)
    if x < a + 1.0:
        # Series representation for P(a, x), then Q = 1 - P.
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_val = total * math.exp(-x + a * math.log(x) - log_gamma_a)
        return max(0.0, min(1.0, 1.0 - p_val))

    # Lentz's continued fraction for Q(a, x).
    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q_val = math.exp(-x + a * math.log(x) - log_gamma_a) * h
    return max(0.0, min(1.0, q_val))


def chi_square_p_value(statistic: float, df: int) -> float:
    """Return right-tail p-value for a Pearson chi-square statistic with ``df`` degrees of freedom."""
    if df <= 0:
        return 1.0
    return _regularized_upper_gamma(0.5 * df, 0.5 * max(0.0, statistic))


@dataclass(frozen=True)
class DistributionalEquivalenceReport:
    """Statistical verification that speculative sampling matches target distribution ``p``."""

    num_samples: int
    total_variation_distance: float
    l1_distance: float
    l_inf_distance: float
    chi_square_stat: float
    chi_square_df: int
    chi_square_p_value: float
    empirical_acceptance_rate: float
    theoretical_acceptance_rate: float
    empirical_probs: np.ndarray
    target_probs: np.ndarray
    passed: bool


def verify_distributional_equivalence(
    p: ArrayLike,
    q: ArrayLike,
    num_samples: int = 50_000,
    seed: int = 42,
    tvd_threshold: float = 0.015,
    p_value_threshold: float = 0.01,
) -> DistributionalEquivalenceReport:
    """Empirically verify that speculative rejection sampling is lossless (exact match to ``p``).

    Vectorizes ``num_samples`` independent trials of Algorithm 1 (Leviathan et al. 2023)
    and compares the empirical distribution against exact ``p`` via Total Variation Distance,
    L1/L-inf norms, Pearson chi-square goodness-of-fit, and the theoretical acceptance identity
    ``E[accept] = sum_x min(p(x), q(x)) = 1 - TVD(p, q)``.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    p_arr = _validate_prob_vector(to_numpy(p, dtype=np.float64), "p")
    q_arr = _validate_prob_vector(to_numpy(q, dtype=np.float64), "q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q shape mismatch: {p_arr.shape} vs {q_arr.shape}")

    rng = np.random.default_rng(seed)
    vocab_size = p_arr.size

    # Step 1: sample draft tokens x ~ q
    q_cdf = np.cumsum(q_arr)
    q_cdf[-1] = 1.0
    u_draft = rng.random(num_samples)
    draft_tokens = np.minimum(np.searchsorted(q_cdf, u_draft, side="right"), vocab_size - 1)

    # Step 2: accept with prob min(1, p(x) / q(x))
    px = p_arr[draft_tokens]
    qx = q_arr[draft_tokens]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(qx > 0.0, px / qx, np.where(px > 0.0, 1.0, 0.0))
    accept_probs = np.minimum(1.0, ratios)
    accepted_mask = rng.random(num_samples) < accept_probs

    # Step 3: sample rejected tokens from residual norm(max(0, p - q))
    emitted = draft_tokens.copy()
    num_rejected = int(np.sum(~accepted_mask))
    if num_rejected > 0:
        res = residual_distribution(p_arr, q_arr)
        res_cdf = np.cumsum(res)
        res_cdf[-1] = 1.0
        u_res = rng.random(num_rejected)
        emitted[~accepted_mask] = np.minimum(
            np.searchsorted(res_cdf, u_res, side="right"), vocab_size - 1
        )

    counts = np.bincount(emitted, minlength=vocab_size).astype(np.float64)
    empirical_probs = counts / float(num_samples)

    diff = np.abs(empirical_probs - p_arr)
    l1 = float(np.sum(diff))
    tvd = 0.5 * l1
    l_inf = float(np.max(diff))

    expected = p_arr * float(num_samples)
    valid = expected >= 5.0
    if int(np.sum(valid)) >= 2:
        chi2 = float(np.sum((counts[valid] - expected[valid]) ** 2 / expected[valid]))
        df = int(np.sum(valid)) - 1
        p_val = chi_square_p_value(chi2, df)
    else:
        chi2 = 0.0
        df = 0
        p_val = 1.0

    theoretical_accept = float(np.sum(np.minimum(p_arr, q_arr)))
    empirical_accept = float(np.mean(accepted_mask))

    passed = (tvd <= tvd_threshold) and (p_val >= p_value_threshold)
    return DistributionalEquivalenceReport(
        num_samples=num_samples,
        total_variation_distance=tvd,
        l1_distance=l1,
        l_inf_distance=l_inf,
        chi_square_stat=chi2,
        chi_square_df=df,
        chi_square_p_value=p_val,
        empirical_acceptance_rate=empirical_accept,
        theoretical_acceptance_rate=theoretical_accept,
        empirical_probs=empirical_probs,
        target_probs=p_arr,
        passed=passed,
    )
