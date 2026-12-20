"""Analytical speedup model vs empirical speculative decoding benchmark suite & CLI.

Implements Leviathan et al. (2023) Theorem 3.8:
    E[tokens / step] = (1 - alpha^(gamma + 1)) / (1 - alpha)
    Speedup(alpha, gamma, c) = (1 - alpha^(gamma + 1)) / ((1 - alpha) * (gamma * c + 1))

and validates the closed-form formula against Monte Carlo simulations of the exact
rejection sampler across (gamma, alpha, cost_ratio) grids, plus optional end-to-end
neural LM benchmarks.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from specdecode.engine import LinearLM, SpeculativeDecoder
from specdecode.kv_cache import PagedKVCacheManager
from specdecode.sampling import SamplingConfig, speculative_rejection_sample


def analytical_expected_tokens(alpha: float, gamma: int) -> float:
    """Expected tokens emitted per target verification step under i.i.d. acceptance ``alpha``."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if gamma == 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-12:
        return float(gamma + 1)
    return float((1.0 - alpha ** (gamma + 1)) / (1.0 - alpha))


def analytical_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Analytical wall-clock speedup over standard autoregressive decoding.

    Args:
        alpha: Token acceptance probability in ``[0, 1]``.
        gamma: Number of draft tokens speculated per target verification pass.
        cost_ratio: Draft-to-target single-step latency ratio ``c = T_draft / T_target >= 0``.
    """
    if cost_ratio < 0.0:
        raise ValueError(f"cost_ratio must be >= 0.0, got {cost_ratio}")
    expected_tokens = analytical_expected_tokens(alpha, gamma)
    return expected_tokens / (gamma * cost_ratio + 1.0)


def optimal_gamma(
    alpha: float,
    cost_ratio: float,
    min_gamma: int = 1,
    max_gamma: int = 16,
) -> tuple[int, float]:
    """Return ``(best_gamma, max_speedup)`` maximizing analytical speedup over integer gammas."""
    if min_gamma < 1 or max_gamma < min_gamma:
        raise ValueError(f"Invalid gamma bounds: [{min_gamma}, {max_gamma}]")
    best_g = min_gamma
    best_s = -1.0
    for g in range(min_gamma, max_gamma + 1):
        s = analytical_speedup(alpha, g, cost_ratio)
        if s > best_s:
            best_s = s
            best_g = g
    return best_g, best_s


def construct_pair_with_acceptance(
    alpha: float,
    vocab_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact distributions ``(p, q)`` whose theoretical acceptance rate is ``alpha``.

    Since ``E[accept] = sum_x min(p(x), q(x)) = 1 - TVD(p, q)``, setting ``p`` to concentrate
    mass ``alpha`` on the first half of the vocabulary (shared with ``q``) and transferring
    exactly ``1 - alpha`` mass to disjoint supports guarantees ``sum(min(p, q)) == alpha``
    identically.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")

    half = vocab_size // 2
    p = np.zeros(vocab_size, dtype=np.float64)
    q = np.zeros(vocab_size, dtype=np.float64)

    # Disjoint shifts of mass (1 - alpha):
    # - Token 0 carries extra target mass (1 - alpha)
    # - Token half carries extra draft mass (1 - alpha)
    # - Shared mass alpha is spread across the remaining tokens.
    p[0] = 1.0 - alpha
    q[half] = 1.0 - alpha

    if vocab_size == 2:
        p[1] = alpha
        q[1] = alpha
    else:
        shared_indices = [i for i in range(vocab_size) if i not in (0, half)]
        shared_mass = alpha / float(len(shared_indices))
        p[shared_indices] = shared_mass
        q[shared_indices] = shared_mass

    # Verify normalization cleanly (exact to machine precision).
    p /= np.sum(p)
    q /= np.sum(q)
    return p, q


@dataclass(frozen=True)
class BenchmarkRow:
    """Single grid entry comparing analytical speedup against empirical rejection simulation."""

    alpha: float
    gamma: int
    cost_ratio: float
    analytical_tokens_per_step: float
    empirical_tokens_per_step: float
    empirical_acceptance_rate: float
    analytical_speedup: float
    empirical_speedup: float
    rel_error_pct: float


def simulate_speculative_speedup(
    alpha: float,
    gamma: int,
    cost_ratio: float,
    num_steps: int = 1500,
    vocab_size: int = 32,
    seed: int = 42,
) -> BenchmarkRow:
    """Empirically simulate ``num_steps`` verification cycles of exact rejection sampling."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")

    p, q = construct_pair_with_acceptance(alpha=alpha, vocab_size=vocab_size)
    rng = np.random.default_rng(seed)

    q_cdf = np.cumsum(q)
    q_cdf[-1] = 1.0
    q_mat = np.broadcast_to(q, (gamma, vocab_size))
    p_mat = np.broadcast_to(p, (gamma + 1, vocab_size))

    total_emitted = 0
    total_accepted = 0
    total_evaluated_drafts = 0

    for _ in range(num_steps):
        u_draft = rng.random(gamma)
        draft_tokens = np.minimum(np.searchsorted(q_cdf, u_draft, side="right"), vocab_size - 1)
        res = speculative_rejection_sample(
            draft_tokens=draft_tokens.tolist(),
            draft_probs=q_mat,
            target_probs=p_mat,
            rng=rng,
            greedy=False,
        )
        total_emitted += len(res.emitted_tokens)
        total_accepted += res.num_accepted
        total_evaluated_drafts += len(res.acceptance_probs)

    emp_tok_per_step = total_emitted / float(num_steps)
    emp_acc_rate = (
        total_accepted / float(total_evaluated_drafts) if total_evaluated_drafts > 0 else 0.0
    )
    ana_tok_per_step = analytical_expected_tokens(alpha, gamma)
    ana_speedup = analytical_speedup(alpha, gamma, cost_ratio)
    emp_speedup = emp_tok_per_step / (gamma * cost_ratio + 1.0)
    rel_err = abs(emp_speedup - ana_speedup) / max(ana_speedup, 1e-12) * 100.0

    return BenchmarkRow(
        alpha=alpha,
        gamma=gamma,
        cost_ratio=cost_ratio,
        analytical_tokens_per_step=ana_tok_per_step,
        empirical_tokens_per_step=emp_tok_per_step,
        empirical_acceptance_rate=emp_acc_rate,
        analytical_speedup=ana_speedup,
        empirical_speedup=emp_speedup,
        rel_error_pct=rel_err,
    )


def run_benchmark_grid(
    gammas: Sequence[int] = (2, 4, 6, 8),
    alphas: Sequence[float] = (0.5, 0.7, 0.85, 0.95),
    cost_ratios: Sequence[float] = (0.05, 0.10),
    num_steps: int = 1500,
    seed: int = 42,
) -> list[BenchmarkRow]:
    """Run analytical vs empirical benchmarks over the Cartesian grid of parameters."""
    rows: list[BenchmarkRow] = []
    run_idx = 0
    for c in cost_ratios:
        for alpha in alphas:
            for gamma in gammas:
                rows.append(
                    simulate_speculative_speedup(
                        alpha=float(alpha),
                        gamma=int(gamma),
                        cost_ratio=float(c),
                        num_steps=num_steps,
                        seed=seed + run_idx,
                    )
                )
                run_idx += 1
    return rows


def format_markdown_table(rows: Sequence[BenchmarkRow]) -> str:
    """Format benchmark rows into a clean GitHub-Flavored Markdown comparison table."""
    header = (
        "| Cost Ratio (c) | Alpha | Gamma | Analytical Tok/Step | Empirical Tok/Step "
        "| Analytical Speedup | Empirical Speedup | Rel. Error |"
    )
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.cost_ratio:.2f} | {r.alpha:.2f} | {r.gamma} "
            f"| {r.analytical_tokens_per_step:.3f} | {r.empirical_tokens_per_step:.3f} "
            f"| {r.analytical_speedup:.2f}x | {r.empirical_speedup:.2f}x | {r.rel_error_pct:.2f}% |"
        )
    return "\n".join(lines)


def run_end_to_end_demo(
    max_new_tokens: int = 64,
    gamma: int = 4,
    seed: int = 7,
) -> str:
    """Run an end-to-end CPU speculative decoding comparison with ``LinearLM`` + ``PagedKVCacheManager``."""
    target = LinearLM(vocab_size=64, d_model=32, seed=seed, step_latency_ms=10.0)
    draft = target.create_draft_variant(noise_std=0.05, step_latency_ms=0.6, seed=seed + 1)
    kv = PagedKVCacheManager(num_blocks=64, block_size=8, num_layers=2, num_heads=4, head_dim=8)
    decoder = SpeculativeDecoder(
        target_model=target,
        draft_model=draft,
        sampling_config=SamplingConfig(temperature=0.8, top_p=0.95),
        kv_cache=kv,
    )
    prompt = [1, 5, 12, 23, 7, 19, 3, 11]

    ar_res = decoder.generate_autoregressive(prompt, max_new_tokens=max_new_tokens, greedy=True)
    spec_res = decoder.generate(prompt, max_new_tokens=max_new_tokens, gamma=gamma, greedy=True)
    adapt_res = decoder.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        gamma=gamma,
        adaptive_gamma=True,
        seed=seed,
    )
    tree_res = decoder.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        gamma=gamma,
        branching_factor=2,
        greedy=True,
    )

    exact_greedy_match = ar_res.output_tokens == spec_res.output_tokens == tree_res.output_tokens
    lines = [
        "### End-to-End Speculative Decoding Telemetry (`LinearLM` + `PagedKVCacheManager`)",
        "",
        "| Mode | Target Steps | Tokens/Step | Acceptance Rate | KV Rollbacks | Sim. Speedup |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| Autoregressive Baseline (greedy) | {ar_res.telemetry.num_steps} "
            f"| {ar_res.telemetry.mean_tokens_per_step:.2f} | — | 0 | 1.00x |"
        ),
        (
            f"| Linear Speculative (greedy, gamma={gamma}) | {spec_res.telemetry.num_steps} "
            f"| {spec_res.telemetry.mean_tokens_per_step:.2f} "
            f"| {spec_res.telemetry.mean_acceptance_rate:.1%} "
            f"| {spec_res.telemetry.kv_rollbacks} | {spec_res.telemetry.simulated_speedup:.2f}x |"
        ),
        (
            f"| Adaptive-Gamma Speculative (stochastic) | {adapt_res.telemetry.num_steps} "
            f"| {adapt_res.telemetry.mean_tokens_per_step:.2f} "
            f"| {adapt_res.telemetry.mean_acceptance_rate:.1%} "
            f"| {adapt_res.telemetry.kv_rollbacks} | {adapt_res.telemetry.simulated_speedup:.2f}x |"
        ),
        (
            f"| Tree Speculative (greedy, width=2, depth={gamma}) | {tree_res.telemetry.num_steps} "
            f"| {tree_res.telemetry.mean_tokens_per_step:.2f} "
            f"| {tree_res.telemetry.mean_acceptance_rate:.1%} "
            f"| {tree_res.telemetry.kv_rollbacks} | {tree_res.telemetry.simulated_speedup:.2f}x |"
        ),
        "",
        f"Exact greedy token-for-token equivalence (AR == Linear == Tree): **{exact_greedy_match}**",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m specdecode.benchmark",
        description="Analytical vs empirical speculative decoding speedup benchmark suite.",
    )
    parser.add_argument(
        "--gammas",
        type=int,
        nargs="+",
        default=[2, 4, 6, 8],
        help="Speculation lengths (gamma) to evaluate.",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.5, 0.7, 0.85, 0.95],
        help="Target token acceptance rates (alpha) in [0, 1].",
    )
    parser.add_argument(
        "--cost-ratios",
        type=float,
        nargs="+",
        default=[0.05, 0.10],
        help="Draft-to-target single-step latency ratios c = T_draft / T_target.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1500,
        help="Monte Carlo verification steps per grid configuration.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--end-to-end",
        action="store_true",
        help="Also run end-to-end LinearLM + PagedKVCacheManager benchmark.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    rows = run_benchmark_grid(
        gammas=args.gammas,
        alphas=args.alphas,
        cost_ratios=args.cost_ratios,
        num_steps=args.steps,
        seed=args.seed,
    )
    print(format_markdown_table(rows))
    if args.end_to_end:
        print()
        print(run_end_to_end_demo(seed=args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
