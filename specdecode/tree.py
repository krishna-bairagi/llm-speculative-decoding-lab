"""Tree-structured speculative verification (Medusa / EAGLE / SpecInfer-style).

Represents candidate multi-branch draft continuations as a rooted token tree,
flattens the tree in topological order with exact causal ancestor attention masks
and depth-aligned position IDs, and performs both exact greedy verification and
exact lossless stochastic multi-branch verification (SpecInfer sequential residual).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from specdecode.sampling import residual_distribution, sample_categorical, to_numpy


@dataclass
class TreeNode:
    """Single node inside a candidate speculative decoding token tree."""

    node_id: int
    token_id: int
    parent_id: int | None
    depth: int
    draft_prob: float = 1.0
    draft_dist: np.ndarray | None = None
    children: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class FlattenedTree:
    """Topologically flattened representation ready for a single parallel target forward pass."""

    token_ids: np.ndarray  # (N,) int64
    parent_ids: np.ndarray  # (N,) int64 (-1 for root)
    position_ids: np.ndarray  # (N,) int64 (base_position + depth)
    depths: np.ndarray  # (N,) int64
    attention_mask: np.ndarray  # (N, N) bool; mask[i, j] True iff j is ancestor of i (or i == j)
    orig_to_flat: dict[int, int]
    flat_to_orig: list[int]

    @property
    def num_nodes(self) -> int:
        return int(self.token_ids.shape[0])

    @property
    def max_depth(self) -> int:
        return int(np.max(self.depths)) if self.depths.size > 0 else 0

    def additive_attention_mask(self, dtype: type[np.floating] = np.float32) -> np.ndarray:
        """Return float attention bias matrix: ``0.0`` for visible ancestors, ``-inf`` otherwise."""
        mask = np.full(self.attention_mask.shape, -np.inf, dtype=dtype)
        mask[self.attention_mask] = 0.0
        return mask

    def path_to_node(self, flat_idx: int) -> list[int]:
        """Return flattened node indices along the path from root (0) to ``flat_idx``."""
        if not (0 <= flat_idx < self.num_nodes):
            raise IndexError(f"flat_idx {flat_idx} out of bounds for {self.num_nodes} nodes")
        path: list[int] = []
        curr = flat_idx
        while curr != -1:
            path.append(curr)
            curr = int(self.parent_ids[curr])
        path.reverse()
        return path


@dataclass(frozen=True)
class TreeVerificationResult:
    """Result of verifying a candidate token tree against target model distributions."""

    accepted_node_ids: list[int]
    accepted_tokens: list[int]
    bonus_token: int
    nodes_evaluated: int
    max_tree_depth: int

    @property
    def accepted_depth(self) -> int:
        return len(self.accepted_tokens)

    @property
    def emitted_tokens(self) -> list[int]:
        """All committed tokens: accepted draft branch + bonus/correction token."""
        return [*self.accepted_tokens, self.bonus_token]

    @property
    def acceptance_ratio(self) -> float:
        if self.max_tree_depth == 0:
            return 1.0
        return self.accepted_depth / float(self.max_tree_depth)


class TokenTree:
    """Rooted tree of speculative draft continuations.

    Node ``0`` is always the root (the last already-committed token, depth 0).
    All descendants (depth >= 1) represent candidate draft tokens to be verified
    simultaneously in a single target model forward pass using a tree attention mask.
    """

    def __init__(self, root_token: int) -> None:
        self._nodes: list[TreeNode] = [
            TreeNode(
                node_id=0,
                token_id=int(root_token),
                parent_id=None,
                depth=0,
                draft_prob=1.0,
                draft_dist=None,
            )
        ]

    @property
    def root(self) -> TreeNode:
        return self._nodes[0]

    @property
    def nodes(self) -> list[TreeNode]:
        return self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def max_depth(self) -> int:
        return max(node.depth for node in self._nodes)

    def add_child(
        self,
        parent_id: int,
        token_id: int,
        draft_prob: float = 1.0,
        draft_dist: ArrayLike | None = None,
    ) -> int:
        """Attach a candidate child token under ``parent_id`` and return its ``node_id``."""
        if not (0 <= parent_id < len(self._nodes)):
            raise ValueError(f"parent_id {parent_id} does not exist")
        if not (0.0 <= draft_prob <= 1.0 + 1e-9):
            raise ValueError(f"draft_prob must be in [0, 1], got {draft_prob}")

        dist_arr: np.ndarray | None = None
        if draft_dist is not None:
            dist_arr = to_numpy(draft_dist, dtype=np.float64)
            if dist_arr.ndim != 1:
                raise ValueError(f"draft_dist must be 1D, got shape {dist_arr.shape}")

        parent = self._nodes[parent_id]
        new_id = len(self._nodes)
        node = TreeNode(
            node_id=new_id,
            token_id=int(token_id),
            parent_id=parent_id,
            depth=parent.depth + 1,
            draft_prob=float(min(1.0, max(0.0, draft_prob))),
            draft_dist=dist_arr,
        )
        self._nodes.append(node)
        parent.children.append(new_id)
        return new_id

    @classmethod
    def from_chain(
        cls,
        root_token: int,
        draft_tokens: Sequence[int],
        draft_dists: Sequence[ArrayLike] | None = None,
    ) -> TokenTree:
        """Build a linear depth-``gamma`` chain tree (standard speculative decoding)."""
        tree = cls(root_token=root_token)
        if draft_dists is not None and len(draft_dists) != len(draft_tokens):
            raise ValueError(
                f"draft_dists length ({len(draft_dists)}) must match draft_tokens ({len(draft_tokens)})"
            )
        parent_id = 0
        for i, tok in enumerate(draft_tokens):
            dist = None
            prob = 1.0
            if draft_dists is not None:
                dist = to_numpy(draft_dists[i], dtype=np.float64)
                prob = float(dist[int(tok)])
            parent_id = tree.add_child(parent_id, int(tok), draft_prob=prob, draft_dist=dist)
        return tree

    @classmethod
    def from_paths(
        cls,
        root_token: int,
        paths: Sequence[Sequence[int]],
        path_probs: Sequence[Sequence[float]] | None = None,
    ) -> TokenTree:
        """Build a prefix-merged token trie from candidate continuation paths (Medusa/beam style).

        Duplicate prefixes across candidate paths are merged into shared ancestor nodes so
        each unique prefix is evaluated only once in the target model forward pass.
        """
        tree = cls(root_token=root_token)
        if path_probs is not None and len(path_probs) != len(paths):
            raise ValueError("path_probs must have the same number of paths as paths")

        # Map (parent_id, token_id) -> child_node_id for exact trie merging.
        edge_lookup: dict[tuple[int, int], int] = {}
        for p_idx, path in enumerate(paths):
            if path_probs is not None and len(path_probs[p_idx]) != len(path):
                raise ValueError(f"path_probs[{p_idx}] length mismatch with paths[{p_idx}]")
            parent_id = 0
            for step, tok in enumerate(path):
                tok_int = int(tok)
                key = (parent_id, tok_int)
                if key in edge_lookup:
                    parent_id = edge_lookup[key]
                else:
                    prob = float(path_probs[p_idx][step]) if path_probs is not None else 1.0
                    child_id = tree.add_child(parent_id, tok_int, draft_prob=prob)
                    edge_lookup[key] = child_id
                    parent_id = child_id
        return tree

    def token_path(self, node_id: int) -> list[int]:
        """Return token IDs from root (inclusive) to ``node_id`` (inclusive)."""
        if not (0 <= node_id < len(self._nodes)):
            raise IndexError(f"node_id {node_id} out of bounds")
        tokens: list[int] = []
        curr: int | None = node_id
        while curr is not None:
            node = self._nodes[curr]
            tokens.append(node.token_id)
            curr = node.parent_id
        tokens.reverse()
        return tokens

    def flatten(self, base_position: int = 0) -> FlattenedTree:
        """Flatten the tree in topological BFS order with exact tree attention mask and position IDs.

        Guarantees ``parent_ids[i] < i`` for every non-root node ``i > 0``, ensuring
        the attention mask is strictly lower-triangular and every node attends solely
        to itself and its causal ancestors (never to siblings or unrelated branches).
        """
        if base_position < 0:
            raise ValueError(f"base_position must be >= 0, got {base_position}")

        flat_to_orig: list[int] = []
        orig_to_flat: dict[int, int] = {}
        queue: deque[int] = deque([0])

        while queue:
            orig_id = queue.popleft()
            flat_idx = len(flat_to_orig)
            flat_to_orig.append(orig_id)
            orig_to_flat[orig_id] = flat_idx
            for child_orig in self._nodes[orig_id].children:
                queue.append(child_orig)

        n = len(flat_to_orig)
        token_ids = np.empty(n, dtype=np.int64)
        parent_ids = np.full(n, -1, dtype=np.int64)
        depths = np.empty(n, dtype=np.int64)
        attention_mask = np.zeros((n, n), dtype=bool)

        for flat_idx, orig_id in enumerate(flat_to_orig):
            node = self._nodes[orig_id]
            token_ids[flat_idx] = node.token_id
            depths[flat_idx] = node.depth
            attention_mask[flat_idx, flat_idx] = True
            if node.parent_id is not None:
                parent_flat = orig_to_flat[node.parent_id]
                parent_ids[flat_idx] = parent_flat
                # Ancestors of node = {node} U ancestors(parent)
                attention_mask[flat_idx, :] |= attention_mask[parent_flat, :]

        position_ids = depths + int(base_position)
        return FlattenedTree(
            token_ids=token_ids,
            parent_ids=parent_ids,
            position_ids=position_ids,
            depths=depths,
            attention_mask=attention_mask,
            orig_to_flat=orig_to_flat,
            flat_to_orig=flat_to_orig,
        )


def verify_tree_greedy(
    tree: TokenTree,
    target_probs: ArrayLike,
    flattened: FlattenedTree | None = None,
) -> TreeVerificationResult:
    """Perform exact greedy tree verification (Medusa / SpecInfer greedy decoding).

    Given ``target_probs`` of shape ``(N, vocab_size)`` aligned with ``tree.flatten()``,
    walks from the root along the unique path matching ``argmax(target_probs[node])`` at
    every step, returning the longest accepted branch plus the greedy bonus token.
    """
    flat = flattened if flattened is not None else tree.flatten()
    p_mat = to_numpy(target_probs, dtype=np.float64)
    if p_mat.ndim != 2 or p_mat.shape[0] != flat.num_nodes:
        raise ValueError(
            f"target_probs must have shape ({flat.num_nodes}, vocab_size), got {p_mat.shape}"
        )

    accepted_nodes: list[int] = []
    accepted_tokens: list[int] = []
    curr_orig = 0

    while True:
        curr_flat = flat.orig_to_flat[curr_orig]
        target_tok = int(np.argmax(p_mat[curr_flat]))

        matched_child: int | None = None
        for child_orig in tree.nodes[curr_orig].children:
            if tree.nodes[child_orig].token_id == target_tok:
                matched_child = child_orig
                break

        if matched_child is None:
            return TreeVerificationResult(
                accepted_node_ids=accepted_nodes,
                accepted_tokens=accepted_tokens,
                bonus_token=target_tok,
                nodes_evaluated=flat.num_nodes,
                max_tree_depth=flat.max_depth,
            )

        accepted_nodes.append(matched_child)
        accepted_tokens.append(target_tok)
        curr_orig = matched_child


def verify_tree_stochastic(
    tree: TokenTree,
    target_probs: ArrayLike,
    rng: np.random.Generator | None = None,
    flattened: FlattenedTree | None = None,
) -> TreeVerificationResult:
    """Perform exact lossless multi-branch stochastic tree verification (SpecInfer).

    At each node ``curr`` starting from root:
      - Maintain residual target distribution ``p_res = target_probs[curr]``.
      - For each candidate child ``c`` (with token ``x`` and draft distribution ``q_c``):
          * Accept ``c`` with probability ``min(1, p_res(x) / q_c(x))``.
          * If accepted, advance ``curr = c`` and proceed to the next depth.
          * If rejected, update ``p_res <- norm(max(0, p_res - q_c))`` (when full
            ``draft_dist`` is present) before testing the next sibling.
      - When no child is accepted (or at a leaf), sample the bonus/correction token
        from ``p_res``.

    When all siblings provide full ``draft_dist`` vectors, the marginal token distribution
    at every depth equals ``target_probs`` identically (SpecInfer Theorem 4.1).
    """
    generator = rng if rng is not None else np.random.default_rng()
    flat = flattened if flattened is not None else tree.flatten()
    p_mat = to_numpy(target_probs, dtype=np.float64)
    if p_mat.ndim != 2 or p_mat.shape[0] != flat.num_nodes:
        raise ValueError(
            f"target_probs must have shape ({flat.num_nodes}, vocab_size), got {p_mat.shape}"
        )
    vocab_size = p_mat.shape[1]

    accepted_nodes: list[int] = []
    accepted_tokens: list[int] = []
    curr_orig = 0

    while True:
        curr_flat = flat.orig_to_flat[curr_orig]
        p_res = np.maximum(p_mat[curr_flat].copy(), 0.0)
        p_sum = float(np.sum(p_res))
        if p_sum <= 0.0:
            raise ValueError(f"target_probs[{curr_flat}] sums to zero")
        p_res /= p_sum

        accepted_child: int | None = None
        for child_orig in tree.nodes[curr_orig].children:
            child = tree.nodes[child_orig]
            tok = child.token_id
            if not (0 <= tok < vocab_size):
                raise ValueError(f"child token {tok} out of range [0, {vocab_size})")

            px = float(p_res[tok])
            if child.draft_dist is not None:
                q_dist = np.maximum(child.draft_dist, 0.0)
                q_sum = float(np.sum(q_dist))
                if q_sum <= 0.0:
                    raise ValueError(f"draft_dist for node {child_orig} sums to zero")
                q_dist = q_dist / q_sum
                qx = float(q_dist[tok])
            else:
                q_dist = None
                qx = float(child.draft_prob)

            alpha = (1.0 if px > 0.0 else 0.0) if qx == 0.0 else min(1.0, px / qx)

            if float(generator.random()) < alpha:
                accepted_child = child_orig
                break

            # Rejected this sibling: update residual target distribution for remaining siblings.
            if q_dist is not None:
                p_res = residual_distribution(p_res, q_dist)
            else:
                # Without full q_dist, subtract point mass up to qx and renormalize safely.
                updated = p_res.copy()
                updated[tok] = max(0.0, updated[tok] - qx)
                rem = float(np.sum(updated))
                if rem > 1e-12:
                    p_res = updated / rem

        if accepted_child is None:
            bonus = sample_categorical(p_res, generator)
            return TreeVerificationResult(
                accepted_node_ids=accepted_nodes,
                accepted_tokens=accepted_tokens,
                bonus_token=bonus,
                nodes_evaluated=flat.num_nodes,
                max_tree_depth=flat.max_depth,
            )

        accepted_nodes.append(accepted_child)
        accepted_tokens.append(tree.nodes[accepted_child].token_id)
        curr_orig = accepted_child
