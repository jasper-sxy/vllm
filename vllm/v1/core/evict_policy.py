# SPDX-License-Identifier: Apache-2.0
# HPML project: pluggable eviction order for the GPU prefix cache.
#
# vLLM keeps the free blocks of the KV cache in a FreeKVCacheBlockQueue.
# Reusing a block pops the head; a freed block that holds a cached hash goes
# to the tail, one without a hash to the head. That order *is* the eviction
# policy (LRU).
#
# KV_EVICT_POLICY chooses what orders the free blocks of the GPU pool:
#     lru        (default, also when unset) the original FreeKVCacheBlockQueue,
#                unchanged; no hook below is ever called
#     lru_iface  LRU rewritten on this interface; must behave exactly like
#                `lru` (tests, and the overhead of the interface itself)
# Later steps register more policies in POLICIES.
#
# A policy object takes the queue's place. It offers the queue methods the
# block pool uses (popleft, popleft_n, remove, append, append_n, prepend_n,
# num_free_blocks, get_all_free_blocks) and receives these hooks:
#     on_hit(block)       BlockPool.touch: a cached block was hit (free or in
#                         use; if it was free it has already been removed)
#     on_alloc(block)     BlockPool.get_new_blocks: the block was reused for new
#                         data (its old hash, if any, is already gone)
#     on_register(block)  BlockPool.cache_full_blocks: the block got a hash
#     on_admit(request, num_hit_tokens)
#                         KVCacheManager.allocate_slots for a waiting or
#                         preempted request, after the capacity check passed
#                         and before its hit blocks are touched
#     on_arrive(request)  Scheduler.add_request: a new request is waiting
#     on_leave(request)   KVCacheManager.free: the request is done or aborted
#     on_reset()          BlockPool.reset_prefix_cache
# Only the GPU pool uses a policy; CPU pools (KV offloading) keep the queue.
import os
import time
from collections import OrderedDict
from collections.abc import Iterator
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

POLICY_ENV = "KV_EVICT_POLICY"
DEFAULT_POLICY = "lru"


class EvictionPolicy:
    """Orders the free blocks (ref_cnt == 0) of one block pool.

    Subclasses implement __len__, pop, remove, append_n, prepend_n and
    iter_free_blocks; the queue-compatible methods are built on those.
    Blocks are kept by block_id (KVCacheBlock is not hashable).
    """

    name = "base"

    def __init__(self, blocks: list[KVCacheBlock], hash_block_size: int):
        self.hash_block_size = hash_block_size
        self.clock = time.monotonic

    # --- what subclasses implement ------------------------------------------
    def __len__(self) -> int:
        raise NotImplementedError

    def pop(self) -> KVCacheBlock:
        """Remove and return the block to reuse next (the victim)."""
        raise NotImplementedError

    def remove(self, block: KVCacheBlock) -> None:
        """A free block was hit and leaves the free set."""
        raise NotImplementedError

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        """Freed blocks, in vLLM's order (first = evict first among them)."""
        raise NotImplementedError

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        """Freed blocks without a hash: every policy reuses these first."""
        raise NotImplementedError

    def iter_free_blocks(self) -> Iterator[KVCacheBlock]:
        """All free blocks in the order they would be evicted (for tests)."""
        raise NotImplementedError

    # --- FreeKVCacheBlockQueue-compatible surface ----------------------------
    @property
    def num_free_blocks(self) -> int:
        return len(self)

    def popleft(self) -> KVCacheBlock:
        if len(self) == 0:
            raise ValueError("No free blocks available")
        return self.pop()

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        assert len(self) >= n
        return [self.pop() for _ in range(n)]

    def append(self, block: KVCacheBlock) -> None:
        self.append_n([block])

    def get_all_free_blocks(self) -> list[KVCacheBlock]:
        return list(self.iter_free_blocks())

    def iter_blocks_after(self, cursor: KVCacheBlock | None) -> Iterator[KVCacheBlock]:
        raise NotImplementedError(
            f"{POLICY_ENV}={self.name} does not support KV offloading; "
            f"use {POLICY_ENV}=lru"
        )

    # --- hooks (no-ops by default) -------------------------------------------
    def on_hit(self, block: KVCacheBlock) -> None:
        pass

    def on_alloc(self, block: KVCacheBlock) -> None:
        pass

    def on_register(self, block: KVCacheBlock) -> None:
        pass

    def on_admit(self, request: "Request", num_hit_tokens: int) -> None:
        pass

    def on_arrive(self, request: "Request") -> None:
        pass

    def on_leave(self, request: "Request") -> None:
        pass

    def on_reset(self) -> None:
        pass

    def describe(self) -> str:
        return self.name


class LRUIface(EvictionPolicy):
    """vLLM's LRU, rewritten on the policy interface.

    The native queue is one list: blocks without a hash are prepended, blocks
    with a hash appended, victims popped from the head. Every block appended
    lands after all blocks that were in the list at start-up, so the list is
    always [prepended and start-up blocks] + [appended blocks]; we keep the two
    parts as two ordered dicts and pop from the first one first.
    """

    name = "lru_iface"

    def __init__(self, blocks: list[KVCacheBlock], hash_block_size: int):
        super().__init__(blocks, hash_block_size)
        self.head: OrderedDict[int, KVCacheBlock] = OrderedDict(
            (b.block_id, b) for b in blocks
        )
        self.tail: OrderedDict[int, KVCacheBlock] = OrderedDict()

    def __len__(self) -> int:
        return len(self.head) + len(self.tail)

    def pop(self) -> KVCacheBlock:
        if self.head:
            return self.head.popitem(last=False)[1]
        return self.tail.popitem(last=False)[1]

    def remove(self, block: KVCacheBlock) -> None:
        if self.head.pop(block.block_id, None) is None:
            del self.tail[block.block_id]

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in blocks:
            self.tail[b.block_id] = b

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in reversed(blocks):  # keep the list's own order at the head
            self.head[b.block_id] = b
            self.head.move_to_end(b.block_id, last=False)

    def iter_free_blocks(self) -> Iterator[KVCacheBlock]:
        yield from self.head.values()
        yield from self.tail.values()


POLICIES: dict[str, type[EvictionPolicy]] = {
    "lru_iface": LRUIface,
}


def policy_name() -> str:
    return os.environ.get(POLICY_ENV, "").strip().lower() or DEFAULT_POLICY


def make_free_block_queue(
    blocks: list[KVCacheBlock], hash_block_size: int, use_policy: bool
) -> tuple["FreeKVCacheBlockQueue | EvictionPolicy", EvictionPolicy | None]:
    """Return (free block queue, policy or None).

    With KV_EVICT_POLICY unset or "lru", or use_policy False (non-GPU pools),
    this is the original FreeKVCacheBlockQueue and no policy.
    """
    name = policy_name()
    if not use_policy or name == DEFAULT_POLICY:
        return FreeKVCacheBlockQueue(blocks), None
    cls = POLICIES.get(name)
    if cls is None:
        valid = ", ".join([DEFAULT_POLICY, *sorted(POLICIES)])
        raise ValueError(f"Unknown {POLICY_ENV}={name!r}; valid: {valid}")
    policy = cls(blocks, hash_block_size)
    logger.info("KV eviction policy: %s", policy.describe())
    return policy, policy
