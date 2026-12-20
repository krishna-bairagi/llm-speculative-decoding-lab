"""Tests for analytical speedup model, empirical simulation, and CLI benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from specdecode.benchmark import (
    analytical_expected_tokens,
    analytical_speedup,
    construct_pair_with_acceptance,
    format_markdown_table,
    main,
    optimal_gamma,
    run_benchmark_grid,
    simulate_speculative_speedup,
)


class TestAnalyticalAndEmpiricalBenchmark:
    def test_analytical_boundary_cases(self) -> None:
        assert np.isclose(analytical_expected_tokens(0.0, 5), 1.0)
        assert np.isclose(analytical_expected_tokens(1.0, 5), 6.0)
        assert np.isclose(analytical_expected_tokens(0.8, 0), 1.0)
        # Closed form: (1 - 0.8^5) / (1 - 0.8) = 3.3616
        assert np.isclose(analytical_expected_tokens(0.8, 4), (1.0 - 0.8**5) / 0.2)
        assert np.isclose(analytical_speedup(0.8, 4, 0.05), ((1.0 - 0.8**5) / 0.2) / 1.2)

    def test_optimal_gamma_increases_with_alpha_and_decreases_with_cost(self) -> None:
        g_low, s_low = optimal_gamma(alpha=0.5, cost_ratio=0.10)
        g_high, s_high = optimal_gamma(alpha=0.95, cost_ratio=0.10)
        assert g_high > g_low
        assert s_high > s_low

        g_cheap, _ = optimal_gamma(alpha=0.85, cost_ratio=0.02)
        g_expensive, _ = optimal_gamma(alpha=0.85, cost_ratio=0.25)
        assert g_cheap > g_expensive

    @pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.75, 0.95, 1.0])
    def test_construct_pair_has_exact_acceptance_rate(self, alpha: float) -> None:
        p, q = construct_pair_with_acceptance(alpha=alpha, vocab_size=32)
        assert np.isclose(p.sum(), 1.0)
        assert np.isclose(q.sum(), 1.0)
        exact_accept = float(np.sum(np.minimum(p, q)))
        assert np.isclose(exact_accept, alpha, atol=1e-12)

    @pytest.mark.parametrize(
        ("alpha", "gamma", "c"), [(0.5, 4, 0.05), (0.85, 6, 0.10), (0.95, 4, 0.05)]
    )
    def test_empirical_simulation_matches_analytical_formula(
        self,
        alpha: float,
        gamma: int,
        c: float,
    ) -> None:
        row = simulate_speculative_speedup(
            alpha=alpha,
            gamma=gamma,
            cost_ratio=c,
            num_steps=2500,
            seed=42,
        )
        assert row.rel_error_pct < 4.0, (
            f"Empirical speedup {row.empirical_speedup:.3f} diverged from analytical "
            f"{row.analytical_speedup:.3f} ({row.rel_error_pct:.2f}%)"
        )

    def test_grid_and_markdown_table_formatting(self) -> None:
        rows = run_benchmark_grid(
            gammas=(2, 4),
            alphas=(0.6, 0.9),
            cost_ratios=(0.05,),
            num_steps=300,
            seed=7,
        )
        assert len(rows) == 4
        md = format_markdown_table(rows)
        lines = md.splitlines()
        assert len(lines) == 6  # header + separator + 4 rows
        assert "| Cost Ratio (c) |" in lines[0]
        assert lines[1].startswith("|---:")

    def test_cli_main_runs_cleanly(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(
            [
                "--gammas",
                "2",
                "4",
                "--alphas",
                "0.7",
                "0.9",
                "--cost-ratios",
                "0.05",
                "--steps",
                "300",
                "--end-to-end",
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "| Cost Ratio (c) |" in captured.out
        assert "Exact greedy token-for-token equivalence" in captured.out
        assert "**True**" in captured.out
