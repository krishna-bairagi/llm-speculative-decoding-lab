"""Paged / Block KV-Cache manager with prefix-sharing and exact speculative rollback.

Models vLLM-style PagedAttention physical block tables combined with Automatic Prefix
Caching (chained content hashing across shared system prompts), Copy-on-Write (CoW)
isolation, LRU eviction of unreferenced cached prefix blocks, and exact KV truncation
when speculative draft tokens are rejected.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


class KVCacheOOMError(RuntimeError):
    """Raised when no physical KV-cache blocks are available or evictable."""


@dataclass
class KVBlock:
    """Fixed-size physical KV-cache block storing ``block_size`` token positions."""

    block_id: int
    block_size: int
    k_data: np.ndarray  # (num_layers, num_heads, block_size, head_dim)
    v_data: np.ndarray  # (num_layers, num_heads, block_size, head_dim)
    num_filled: int = 0
    ref_count: int = 0
    prefix_hash: str | None = None
    token_ids: tuple[int, ...] = ()

    @property
    def is_full(self) -> bool:
        return self.num_filled == self.block_size

    def reset(self) -> None:
        self.k_data.fill(0.0)
        self.v_data.fill(0.0)
        self.num_filled = 0
        self.ref_count = 0
        self.prefix_hash = None
        self.token_ids = ()


@dataclass
class SequenceKVState:
    """Logical-to-physical block mapping for an active decoding sequence."""

    seq_id: int
    block_ids: list[int]
    token_ids: list[int]

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class KVCacheStats:
    """Snapshot of KV-cache utilization, prefix sharing, eviction, and rollback telemetry."""

    total_blocks: int
    allocated_blocks: int
    free_blocks: int
    cached_prefix_blocks: int
    utilization: float
    prefix_hits: int
    prefix_misses: int
    prefix_hit_rate: float
    evictions: int
    rollbacks: int
    tokens_rolled_back: int
    copy_on_write_ops: int


def compute_block_prefix_hash(parent_hash: str | None, tokens: Sequence[int]) -> str:
    """Compute a deterministic chained SHA-256 hash identifying a causal prefix block."""
    h = hashlib.sha256()
    h.update((parent_hash or "ROOT").encode("ascii"))
    h.update(b"|")
    h.update(",".join(str(int(t)) for t in tokens).encode("ascii"))
    return h.hexdigest()


class PagedKVCacheManager:
    """Block-paged KV-cache with chained prefix sharing, LRU eviction, and exact rollback."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        num_layers: int = 2,
        num_heads: int = 4,
        head_dim: int = 8,
        enable_prefix_caching: bool = True,
        dtype: type[np.floating] = np.float32,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be > 0, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        if num_layers <= 0 or num_heads <= 0 or head_dim <= 0:
            raise ValueError("num_layers, num_heads, and head_dim must all be > 0")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.enable_prefix_caching = enable_prefix_caching
        self.dtype = dtype

        shape = (num_layers, num_heads, block_size, head_dim)
        self._blocks: list[KVBlock] = [
            KVBlock(
                block_id=i,
                block_size=block_size,
                k_data=np.zeros(shape, dtype=dtype),
                v_data=np.zeros(shape, dtype=dtype),
            )
            for i in range(num_blocks)
        ]

        # Completely unused blocks (no valid prefix data)
        self._free_pool: list[int] = list(range(num_blocks - 1, -1, -1))
        # Unreferenced full blocks retained for prefix cache reuse, ordered LRU -> MRU
        self._evictable_cache: OrderedDict[int, str] = OrderedDict()
        # prefix_hash -> block_id (both referenced and unreferenced full cached blocks)
        self._prefix_table: dict[str, int] = {}
        # Active sequences
        self._sequences: dict[int, SequenceKVState] = {}

        # Accounting counters
        self._prefix_hits = 0
        self._prefix_misses = 0
        self._evictions = 0
        self._rollbacks = 0
        self._tokens_rolled_back = 0
        self._cow_ops = 0

    @property
    def active_sequences(self) -> list[int]:
        return list(self._sequences.keys())

    def _acquire_empty_block(self) -> KVBlock:
        """Allocate a fresh physical block from free pool or via LRU eviction of cached blocks."""
        if self._free_pool:
            bid = self._free_pool.pop()
            block = self._blocks[bid]
            block.reset()
            block.ref_count = 1
            return block

        if self._evictable_cache:
            bid, old_hash = self._evictable_cache.popitem(last=False)
            if self._prefix_table.get(old_hash) == bid:
                del self._prefix_table[old_hash]
            self._evictions += 1
            block = self._blocks[bid]
            block.reset()
            block.ref_count = 1
            return block

        raise KVCacheOOMError(
            f"KV cache exhausted: all {self.num_blocks} blocks are actively referenced"
        )

    def _release_block(self, block_id: int) -> None:
        """Decrement block refcount; retain full hashed blocks in LRU cache or free immediately."""
        block = self._blocks[block_id]
        if block.ref_count <= 0:
            raise RuntimeError(f"Double release on KV block {block_id}")
        block.ref_count -= 1

        if block.ref_count == 0:
            if (
                self.enable_prefix_caching
                and block.is_full
                and block.prefix_hash is not None
                and self._prefix_table.get(block.prefix_hash) == block_id
            ):
                # Keep full prefix block warm in evictable LRU cache.
                self._evictable_cache[block_id] = block.prefix_hash
                self._evictable_cache.move_to_end(block_id)
            else:
                if (
                    block.prefix_hash is not None
                    and self._prefix_table.get(block.prefix_hash) == block_id
                ):
                    del self._prefix_table[block.prefix_hash]
                block.reset()
                self._free_pool.append(block_id)

    def _touch_cached_block(self, block_id: int) -> None:
        """Increment refcount on an existing cached prefix block and remove from evictable LRU."""
        block = self._blocks[block_id]
        if block.ref_count == 0:
            self._evictable_cache.pop(block_id, None)
        block.ref_count += 1

    def _copy_on_write(self, seq: SequenceKVState, logical_idx: int) -> KVBlock:
        """Clone a shared physical block into a private mutable copy for ``seq``."""
        old_bid = seq.block_ids[logical_idx]
        old_block = self._blocks[old_bid]
        if old_block.ref_count == 1:
            return old_block

        new_block = self._acquire_empty_block()
        new_block.k_data[:, :, : old_block.num_filled, :] = old_block.k_data[
            :, :, : old_block.num_filled, :
        ]
        new_block.v_data[:, :, : old_block.num_filled, :] = old_block.v_data[
            :, :, : old_block.num_filled, :
        ]
        new_block.num_filled = old_block.num_filled
        new_block.token_ids = old_block.token_ids

        self._release_block(old_bid)
        seq.block_ids[logical_idx] = new_block.block_id
        self._cow_ops += 1
        return new_block

    def _chain_hash_up_to(self, seq: SequenceKVState, logical_block_idx: int) -> str | None:
        """Return the prefix hash of the preceding full block, or ``None`` for block 0."""
        if logical_block_idx == 0:
            return None
        prev_block = self._blocks[seq.block_ids[logical_block_idx - 1]]
        return prev_block.prefix_hash

    def allocate_sequence(
        self,
        seq_id: int,
        prompt_tokens: Sequence[int] | None = None,
    ) -> int:
        """Register a new sequence and reuse any matching cached prefix blocks.

        Args:
            seq_id: Unique integer identifier for the sequence.
            prompt_tokens: Optional prompt token IDs to check against the prefix cache.

        Returns:
            Number of leading prompt tokens satisfied directly from cached prefix blocks
            (always a multiple of ``block_size``).
        """
        if seq_id in self._sequences:
            raise ValueError(f"Sequence {seq_id} is already allocated")

        block_ids: list[int] = []
        cached_tokens: list[int] = []

        if prompt_tokens is not None and self.enable_prefix_caching:
            tokens_list = [int(t) for t in prompt_tokens]
            num_full_chunks = len(tokens_list) // self.block_size
            parent_hash: str | None = None

            for chunk_idx in range(num_full_chunks):
                start = chunk_idx * self.block_size
                chunk = tuple(tokens_list[start : start + self.block_size])
                h = compute_block_prefix_hash(parent_hash, chunk)
                cached_bid = self._prefix_table.get(h)
                if cached_bid is not None and self._blocks[cached_bid].token_ids == chunk:
                    self._touch_cached_block(cached_bid)
                    block_ids.append(cached_bid)
                    cached_tokens.extend(chunk)
                    self._prefix_hits += 1
                    parent_hash = h
                else:
                    self._prefix_misses += 1
                    break

        self._sequences[seq_id] = SequenceKVState(
            seq_id=seq_id,
            block_ids=block_ids,
            token_ids=cached_tokens,
        )
        return len(cached_tokens)

    def append_tokens(
        self,
        seq_id: int,
        token_ids: Sequence[int],
        k: np.ndarray,
        v: np.ndarray,
    ) -> None:
        """Append new token K/V tensors to ``seq_id`` across physical blocks.

        Args:
            seq_id: Target sequence ID.
            token_ids: Sequence of ``T`` token IDs being appended.
            k: Key tensor of shape ``(num_layers, num_heads, T, head_dim)``.
            v: Value tensor of shape ``(num_layers, num_heads, T, head_dim)``.
        """
        seq = self._get_seq(seq_id)
        t_len = len(token_ids)
        if t_len == 0:
            return

        expected_shape = (self.num_layers, self.num_heads, t_len, self.head_dim)
        if k.shape != expected_shape or v.shape != expected_shape:
            raise ValueError(
                f"k and v must have shape {expected_shape}, got k={k.shape}, v={v.shape}"
            )

        offset = 0
        while offset < t_len:
            need_new_block = (not seq.block_ids) or self._blocks[seq.block_ids[-1]].is_full
            if need_new_block:
                block = self._acquire_empty_block()
                seq.block_ids.append(block.block_id)
            else:
                block = self._blocks[seq.block_ids[-1]]
                if block.ref_count > 1:
                    block = self._copy_on_write(seq, len(seq.block_ids) - 1)

            space = self.block_size - block.num_filled
            take = min(space, t_len - offset)
            slot_start = block.num_filled
            slot_end = slot_start + take

            block.k_data[:, :, slot_start:slot_end, :] = k[:, :, offset : offset + take, :]
            block.v_data[:, :, slot_start:slot_end, :] = v[:, :, offset : offset + take, :]
            chunk_tokens = [int(t) for t in token_ids[offset : offset + take]]
            block.num_filled = slot_end
            block.token_ids = (*block.token_ids, *chunk_tokens)
            seq.token_ids.extend(chunk_tokens)

            if block.is_full and self.enable_prefix_caching:
                logical_idx = len(seq.block_ids) - 1
                parent_hash = self._chain_hash_up_to(seq, logical_idx)
                h = compute_block_prefix_hash(parent_hash, block.token_ids)
                existing_bid = self._prefix_table.get(h)
                if existing_bid is None:
                    block.prefix_hash = h
                    self._prefix_table[h] = block.block_id
                elif (
                    existing_bid != block.block_id
                    and self._blocks[existing_bid].token_ids == block.token_ids
                ):
                    # Deduplicate physical storage onto the already-cached canonical block.
                    self._touch_cached_block(existing_bid)
                    old_bid = block.block_id
                    seq.block_ids[logical_idx] = existing_bid
                    self._release_block(old_bid)

            offset += take

    def rollback(self, seq_id: int, target_length: int) -> int:
        """Truncate ``seq_id``'s KV cache back to ``target_length`` tokens after rejection.

        Releases trailing blocks wholly past ``target_length``, applies Copy-on-Write if a
        partially retained tail block is shared with another sequence, zeroes stale K/V slots,
        and updates rollback telemetry.

        Returns:
            Number of tokens rolled back.
        """
        seq = self._get_seq(seq_id)
        curr_len = seq.num_tokens
        if not (0 <= target_length <= curr_len):
            raise ValueError(f"target_length must be in [0, {curr_len}], got {target_length}")

        delta = curr_len - target_length
        if delta == 0:
            return 0

        blocks_needed = (target_length + self.block_size - 1) // self.block_size
        while len(seq.block_ids) > blocks_needed:
            popped_bid = seq.block_ids.pop()
            self._release_block(popped_bid)

        remainder = target_length % self.block_size
        if blocks_needed > 0 and remainder != 0:
            tail_idx = blocks_needed - 1
            tail_block = self._blocks[seq.block_ids[tail_idx]]
            if tail_block.ref_count > 1:
                tail_block = self._copy_on_write(seq, tail_idx)
            else:
                # No longer full -> must unregister from prefix table if previously registered.
                if (
                    tail_block.prefix_hash is not None
                    and self._prefix_table.get(tail_block.prefix_hash) == tail_block.block_id
                ):
                    del self._prefix_table[tail_block.prefix_hash]
                tail_block.prefix_hash = None

            tail_block.k_data[:, :, remainder:, :] = 0.0
            tail_block.v_data[:, :, remainder:, :] = 0.0
            tail_block.num_filled = remainder
            tail_block.token_ids = tail_block.token_ids[:remainder]

        seq.token_ids = seq.token_ids[:target_length]
        self._rollbacks += 1
        self._tokens_rolled_back += delta
        return delta

    def get_kv(self, seq_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Materialize contiguous ``(K, V)`` tensors of shape ``(L, H, seq_len, D)``."""
        seq = self._get_seq(seq_id)
        total = seq.num_tokens
        k_out = np.empty((self.num_layers, self.num_heads, total, self.head_dim), dtype=self.dtype)
        v_out = np.empty((self.num_layers, self.num_heads, total, self.head_dim), dtype=self.dtype)

        pos = 0
        for bid in seq.block_ids:
            block = self._blocks[bid]
            n = block.num_filled
            k_out[:, :, pos : pos + n, :] = block.k_data[:, :, :n, :]
            v_out[:, :, pos : pos + n, :] = block.v_data[:, :, :n, :]
            pos += n

        return k_out, v_out

    def sequence_length(self, seq_id: int) -> int:
        return self._get_seq(seq_id).num_tokens

    def sequence_block_ids(self, seq_id: int) -> list[int]:
        return list(self._get_seq(seq_id).block_ids)

    def free_sequence(self, seq_id: int) -> None:
        """Release all blocks referenced by ``seq_id`` and deregister the sequence."""
        seq = self._sequences.pop(seq_id, None)
        if seq is None:
            raise KeyError(f"Sequence {seq_id} does not exist")
        for bid in seq.block_ids:
            self._release_block(bid)

    def stats(self) -> KVCacheStats:
        """Return current memory utilization, prefix-cache, eviction, and rollback metrics."""
        allocated = sum(1 for b in self._blocks if b.ref_count > 0)
        free = len(self._free_pool)
        cached_unreferenced = len(self._evictable_cache)
        total_lookups = self._prefix_hits + self._prefix_misses
        hit_rate = self._prefix_hits / float(total_lookups) if total_lookups > 0 else 0.0
        return KVCacheStats(
            total_blocks=self.num_blocks,
            allocated_blocks=allocated,
            free_blocks=free,
            cached_prefix_blocks=cached_unreferenced,
            utilization=allocated / float(self.num_blocks),
            prefix_hits=self._prefix_hits,
            prefix_misses=self._prefix_misses,
            prefix_hit_rate=hit_rate,
            evictions=self._evictions,
            rollbacks=self._rollbacks,
            tokens_rolled_back=self._tokens_rolled_back,
            copy_on_write_ops=self._cow_ops,
        )

    def _get_seq(self, seq_id: int) -> SequenceKVState:
        seq = self._sequences.get(seq_id)
        if seq is None:
            raise KeyError(f"Sequence {seq_id} is not allocated")
        return seq
