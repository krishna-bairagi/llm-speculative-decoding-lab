# LLM Speculative Decoding Lab

[![CI](https://github.com/krishna-bairagi/llm-speculative-decoding-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/llm-speculative-decoding-lab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A production-grade, mathematically exact Python library and benchmarking suite for **lossless LLM speculative decoding** and inference acceleration—implementing exact rejection sampling ([Leviathan et al., 2023](https://arxiv.org/abs/2211.17192); [Chen et al., 2023](https://arxiv.org/abs/2302.01318)), tree-structured speculative verification (Medusa / EAGLE / [SpecInfer](https://arxiv.org/abs/2305.09781)), paged prefix-sharing KV-cache rollback (vLLM-style), adaptive speculation length ($\gamma$) control, and analytical vs. empirical speedup validation.

The core library runs on **pure NumPy** with zero heavy model downloads required, and includes seamless **PyTorch tensor & `torch.nn.Module` adapters** when PyTorch is installed.

---

## Architecture

```mermaid
flowchart LR
    Prompt["Prompt + Committed Prefix"] --> Draft["Draft Model (LinearLM / NGram / Torch)"]
    Draft -->|"gamma candidate tokens or TokenTree"| Flatten["Topological Flattening & Tree Attention Mask"]
    Draft -->|"Speculative KV append"| KV["PagedKVCacheManager (Prefix Hash + CoW)"]
    Flatten --> Target["Target Model (Parallel Verification Pass)"]
    Target -->|"Target distributions p_0 .. p_gamma"| Verify["Lossless Rejection / Tree Verification"]
    Verify -->|"Rejected suffix"| Rollback["Exact KV-Cache Rollback"]
    Rollback --> KV
    Verify -->|"Accepted prefix + bonus/correction token"| Out["Committed Output Stream"]
    Verify -->|"Step acceptance alpha_t"| Gamma["AdaptiveGammaController (EMA + Analytical argmax)"]
    Gamma -->|"Next gamma"| Draft
```

---

## Key Capabilities

| Module | What It Implements |
|---|---|
| [`specdecode/sampling.py`](specdecode/sampling.py) | Numerically stable `softmax_with_temperature`, `top_k_top_p_filter`, exact lossless `speculative_rejection_sample`, normalized `residual_distribution`, and `verify_distributional_equivalence` (TVD, $L_1$, $L_\infty$, pure-Python Pearson $\chi^2$ $p$-value). |
| [`specdecode/tree.py`](specdecode/tree.py) | `TokenTree` & `FlattenedTree` with prefix-merged trie construction (`from_paths`), topological BFS ordering, causal ancestor `(N, N)` attention masks (boolean + additive `0 / -inf`), depth-aligned `position_ids`, `verify_tree_greedy`, and lossless multi-branch `verify_tree_stochastic` (SpecInfer sequential residual). |
| [`specdecode/kv_cache.py`](specdecode/kv_cache.py) | `PagedKVCacheManager` with fixed-size physical block tables, chained SHA-256 Automatic Prefix Caching across shared system prompts, Copy-on-Write (CoW) isolation, LRU eviction of warm unreferenced blocks, and exact KV rollback/zeroing on draft rejection. |
| [`specdecode/engine.py`](specdecode/engine.py) | `SpeculativeDecoder` with pluggable `CausalLM` models (`LinearLM`, `NGramDraftModel`, `TorchCausalLMAdapter`), EMA-driven `AdaptiveGammaController`, autoregressive baseline, linear & tree speculative modes, and full acceptance/rollback/latency telemetry. |
| [`specdecode/benchmark.py`](specdecode/benchmark.py) | Closed-form Leviathan et al. speedup model vs. Monte Carlo rejection-sampling simulation across $(\alpha, \gamma, c)$ grids, plus end-to-end telemetry CLI (`python -m specdecode.benchmark`). |

---

## Mathematical Foundations

### 1. Lossless Speculative Rejection Sampling

Given draft token $x_i \sim q_i(\cdot)$ and target distribution $p_i(\cdot)$ for $i = 1, \dots, \gamma$:

- **Accept** $x_i$ with probability:
  $$\alpha(x_i) = \min\!\left(1,\; \frac{p_i(x_i)}{q_i(x_i)}\right)$$
- **On first rejection** at position $i$, discard $x_i, \dots, x_\gamma$, roll back the KV cache, and sample a correction token from the normalized residual distribution:
  $$p_{\text{res}}(x) = \frac{\max(0,\; p_i(x) - q_i(x))}{\sum_{y} \max(0,\; p_i(y) - q_i(y))}$$
- **On full acceptance** of all $\gamma$ draft tokens, sample an extra bonus token from $p_{\gamma + 1}(\cdot)$, yielding $\gamma + 1$ committed tokens in a single target forward pass.

The resulting marginal probability of every emitted token equals $p_i(x)$ **identically**, and the expected acceptance rate satisfies $\mathbb{E}[\text{accept}] = \sum_x \min(p(x), q(x)) = 1 - D_{\text{TV}}(p, q)$.

### 2. Multi-Branch Stochastic Tree Verification (SpecInfer)

For a node with candidate children drawn from draft distributions $q_1, \dots, q_K$, sequential residual updates $p^{(k)} \leftarrow \text{norm}(\max(0, p^{(k-1)} - q_k))$ after each rejected sibling preserve exact distributional equivalence to $p$ while strictly increasing single-step acceptance probability over linear chains.

### 3. Analytical Speedup Model

Under token acceptance probability $\alpha \in [0, 1]$, speculation length $\gamma$, and draft-to-target latency ratio $c = T_{\text{draft}} / T_{\text{target}}$:

$$\mathbb{E}[\text{tokens / step}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, \qquad S(\alpha, \gamma, c) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}$$

---

## Quickstart

### Installation

```bash
git clone https://github.com/krishna-bairagi/llm-speculative-decoding-lab.git
cd llm-speculative-decoding-lab
pip install -e ".[dev]"          # Pure NumPy core + pytest/ruff
# pip install -e ".[torch,dev]"  # Optional PyTorch adapter support
```

### End-to-End Speculative Decoding with Paged KV-Cache & Adaptive Gamma

```python
from specdecode import (
    LinearLM,
    PagedKVCacheManager,
    SamplingConfig,
    SpeculativeDecoder,
    verify_distributional_equivalence,
)

# 1. Build a target model and a lightweight distilled/perturbed draft variant
target = LinearLM(vocab_size=64, d_model=32, seed=7, step_latency_ms=10.0)
draft = target.create_draft_variant(noise_std=0.05, step_latency_ms=0.6, seed=8)

# 2. Attach a prefix-sharing PagedKVCacheManager
kv_cache = PagedKVCacheManager(
    num_blocks=64, block_size=8, num_layers=2, num_heads=4, head_dim=8
)
decoder = SpeculativeDecoder(
    target_model=target,
    draft_model=draft,
    sampling_config=SamplingConfig(temperature=0.8, top_p=0.95),
    kv_cache=kv_cache,
)

prompt = [1, 5, 12, 23, 7, 19, 3, 11]

# 3. Compare autoregressive baseline, linear speculative, and tree speculative decoding
ar = decoder.generate_autoregressive(prompt, max_new_tokens=64, greedy=True)
spec = decoder.generate(prompt, max_new_tokens=64, gamma=4, greedy=True)
tree = decoder.generate(prompt, max_new_tokens=64, gamma=4, branching_factor=2, greedy=True)
adapt = decoder.generate(prompt, max_new_tokens=64, gamma=4, adaptive_gamma=True, seed=42)

assert ar.output_tokens == spec.output_tokens == tree.output_tokens  # Exact lossless match
print(f"Linear speedup: {spec.telemetry.simulated_speedup:.2f}x | KV rollbacks: {spec.telemetry.kv_rollbacks}")
print(f"Tree speedup:   {tree.telemetry.simulated_speedup:.2f}x | Acceptance:   {tree.telemetry.mean_acceptance_rate:.1%}")
print(f"Adaptive gamma history: {adapt.telemetry.gamma_history}")

# 4. Statistically verify lossless distributional equivalence
report = verify_distributional_equivalence(
    p=[0.45, 0.25, 0.15, 0.10, 0.05],
    q=[0.20, 0.20, 0.20, 0.20, 0.20],
    num_samples=60_000,
)
print(f"Lossless check passed={report.passed} | TVD={report.total_variation_distance:.5f} | p-val={report.chi_square_p_value:.4f}")
```

### Tree Verification & Attention Mask Construction

```python
import numpy as np
from specdecode import TokenTree, verify_tree_greedy

tree = TokenTree.from_paths(root_token=0, paths=[[10, 20, 30], [10, 21], [11, 22]])
flat = tree.flatten(base_position=12)

print("Flattened tokens: ", flat.token_ids)
print("Position IDs:     ", flat.position_ids)      # Siblings share exact depth position IDs
print("Causal mask shape:", flat.attention_mask.shape) # (7, 7) ancestor-only causal mask
```

### CLI Benchmark

```bash
python -m specdecode.benchmark --gammas 2 4 6 8 --alphas 0.5 0.7 0.85 0.95 --cost-ratios 0.05 0.10 --steps 2000 --end-to-end
```

---

## Benchmarks

### Analytical vs. Empirical Speedup (`steps=2000`, `seed=42`)

| Cost Ratio ($c$) | $\alpha$ | $\gamma$ | Analytical Tok/Step | Empirical Tok/Step | Analytical Speedup | Empirical Speedup | Rel. Error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.50 | 2 | 1.750 | 1.734 | 1.59x | 1.58x | 0.89% |
| 0.05 | 0.50 | 4 | 1.938 | 1.940 | 1.61x | 1.62x | 0.13% |
| 0.05 | 0.70 | 4 | 2.773 | 2.733 | 2.31x | 2.28x | 1.45% |
| 0.05 | 0.70 | 6 | 3.059 | 3.042 | 2.35x | 2.34x | 0.53% |
| 0.05 | 0.85 | 6 | 4.529 | 4.529 | 3.48x | 3.48x | 0.02% |
| 0.05 | 0.85 | 8 | 5.123 | 5.146 | 3.66x | 3.68x | 0.45% |
| 0.05 | 0.95 | 4 | 4.524 | 4.513 | 3.77x | 3.76x | 0.24% |
| 0.05 | 0.95 | 8 | 7.395 | 7.373 | 5.28x | 5.27x | 0.29% |
| 0.10 | 0.70 | 4 | 2.773 | 2.849 | 1.98x | 2.04x | 2.74% |
| 0.10 | 0.85 | 8 | 5.123 | 5.138 | 2.85x | 2.85x | 0.29% |
| 0.10 | 0.95 | 8 | 7.395 | 7.423 | 4.11x | 4.12x | 0.38% |

### End-to-End Telemetry (`LinearLM` + `PagedKVCacheManager`, 64 new tokens)

| Mode | Target Steps | Tokens/Step | Acceptance Rate | KV Rollbacks | Sim. Speedup |
|---|---:|---:|---:|---:|---:|
| Autoregressive Baseline (greedy) | 64 | 1.00 | — | 0 | 1.00x |
| Linear Speculative (greedy, $\gamma=4$) | 16 | 4.00 | 76.6% | 5 | 3.23x |
| Adaptive-Gamma Speculative (stochastic) | 17 | 3.76 | 68.6% | 8 | 3.02x |
| Tree Speculative (greedy, width=2, depth=4) | 15 | 4.27 | 81.7% | 0 | 3.44x |

> Exact greedy token-for-token equivalence across Autoregressive, Linear Speculative, and Tree Speculative decoding: **100% verified**.

---

## Development & Verification

```bash
ruff check .
ruff format --check .
pytest -v
```

### Project Structure

```text
llm-speculative-decoding-lab/
├── specdecode/
│   ├── __init__.py       # Public exports (lazy benchmark loading)
│   ├── sampling.py       # Stable softmax, top-k/top-p, rejection sampling, TVD/chi2 proof
│   ├── tree.py           # TokenTree, causal tree masks, greedy & SpecInfer stochastic verifier
│   ├── kv_cache.py       # Paged block KV-cache, chained prefix hashing, CoW, LRU, rollback
│   ├── engine.py         # SpeculativeDecoder, AdaptiveGammaController, LinearLM, NGram, Torch adapter
│   └── benchmark.py      # Analytical vs. empirical speedup grid & CLI
├── tests/
│   ├── test_sampling.py
│   ├── test_tree.py
│   ├── test_kv_cache.py
│   ├── test_engine.py
│   └── test_benchmark.py
├── .github/workflows/ci.yml
├── pyproject.toml
└── LICENSE
```

---

## License

MIT License © 2025 [Krishna Bairagi](https://github.com/krishna-bairagi).
