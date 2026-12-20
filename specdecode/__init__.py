"""llm-speculative-decoding-lab: Lossless speculative decoding, tree verification & paged KV-cache."""

from __future__ import annotations

from typing import Any

from specdecode.engine import (
    AdaptiveGammaController,
    CausalLM,
    DecodingTelemetry,
    GenerationResult,
    LinearLM,
    NGramDraftModel,
    SpeculativeDecoder,
    TorchCausalLMAdapter,
)
from specdecode.kv_cache import (
    KVBlock,
    KVCacheOOMError,
    KVCacheStats,
    PagedKVCacheManager,
    SequenceKVState,
    compute_block_prefix_hash,
)
from specdecode.sampling import (
    DistributionalEquivalenceReport,
    RejectionResult,
    SamplingConfig,
    logits_to_probs,
    residual_distribution,
    sample_categorical,
    single_step_speculative_sample,
    softmax_with_temperature,
    speculative_rejection_sample,
    to_numpy,
    top_k_top_p_filter,
    verify_distributional_equivalence,
)
from specdecode.tree import (
    FlattenedTree,
    TokenTree,
    TreeNode,
    TreeVerificationResult,
    verify_tree_greedy,
    verify_tree_stochastic,
)

__version__ = "0.1.0"

_BENCHMARK_EXPORTS = frozenset(
    {
        "BenchmarkRow",
        "analytical_expected_tokens",
        "analytical_speedup",
        "format_markdown_table",
        "optimal_gamma",
        "run_benchmark_grid",
        "simulate_speculative_speedup",
    }
)


def __getattr__(name: str) -> Any:
    """Lazy-load benchmark symbols so ``python -m specdecode.benchmark`` avoids runpy warnings."""
    if name in _BENCHMARK_EXPORTS:
        from specdecode import benchmark

        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AdaptiveGammaController",
    "BenchmarkRow",
    "CausalLM",
    "DecodingTelemetry",
    "DistributionalEquivalenceReport",
    "FlattenedTree",
    "GenerationResult",
    "KVBlock",
    "KVCacheOOMError",
    "KVCacheStats",
    "LinearLM",
    "NGramDraftModel",
    "PagedKVCacheManager",
    "RejectionResult",
    "SamplingConfig",
    "SequenceKVState",
    "SpeculativeDecoder",
    "TokenTree",
    "TorchCausalLMAdapter",
    "TreeNode",
    "TreeVerificationResult",
    "__version__",
    "analytical_expected_tokens",
    "analytical_speedup",
    "compute_block_prefix_hash",
    "format_markdown_table",
    "logits_to_probs",
    "optimal_gamma",
    "residual_distribution",
    "run_benchmark_grid",
    "sample_categorical",
    "simulate_speculative_speedup",
    "single_step_speculative_sample",
    "softmax_with_temperature",
    "speculative_rejection_sample",
    "to_numpy",
    "top_k_top_p_filter",
    "verify_distributional_equivalence",
    "verify_tree_greedy",
    "verify_tree_stochastic",
]
