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
#     df         decayed frequency (LRFU) with queue protection: our method
#                  KV_EVICT_HALF_LIFE      seconds, default 30; inf = LFU
#                  KV_EVICT_QUEUE_PROTECT  1 (default) or 0
#                  KV_EVICT_DF_INHERIT     1 (default) or 0: a newly registered
#                                          hash starts from its parent's time
#     slru       segmented LRU (our midterm design)
#                  KV_EVICT_SLRU_FRAC      protected share, default 0.75
#     s3fifo     S3-FIFO (Yang et al., SOSP'23), adapted to a free-block pool
#                  KV_EVICT_S3FIFO_THRESHOLD  hits to move to main, default 1
#
# A policy object takes the queue's place. It offers the queue methods the
# block pool uses (popleft, popleft_n, remove, append, append_n, prepend_n,
# num_free_blocks, get_all_free_blocks) and receives these hooks:
#     on_hit(block)       BlockPool.touch: a cached block was hit (free or in
#                         use; if it was free it has already been removed)
#     on_alloc(block)     BlockPool.get_new_blocks: the block was reused for new
#                         data (its old hash, if any, is already gone)
#     on_register(block, now, parent)
#                         BlockPool.cache_full_blocks: the block got a hash;
#                         parent = hash of the previous block in its chain
#     on_admit(request, num_hit_tokens, now)
#                         KVCacheManager.allocate_slots for a waiting or
#                         preempted request, after the capacity check passed
#                         and before its hit blocks are touched
#     on_arrive(request)  Scheduler.add_request: a new request is waiting
#     on_leave(request)   KVCacheManager.free: the request is done or aborted
#     on_reset()          BlockPool.reset_prefix_cache
# `now` is the policy clock (seconds). With the event log on it is the log's
# own clock, so the simulator can replay a run with exactly the same times.
# Only the GPU pool uses a policy; CPU pools (KV offloading) keep the queue.
import heapq
import math
import os
import time
from collections import OrderedDict
from collections.abc import Iterator
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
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
        self.pool: BlockPool | None = None

    @classmethod
    def from_env(
        cls, blocks: list[KVCacheBlock], hash_block_size: int
    ) -> "EvictionPolicy":
        return cls(blocks, hash_block_size)

    def attach(self, pool: "BlockPool") -> None:
        """Called once by the block pool that uses this policy."""
        self.pool = pool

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

    def on_register(
        self, block: KVCacheBlock, now: float, parent: BlockHash | None = None
    ) -> None:
        pass

    def on_admit(self, request: "Request", num_hit_tokens: int, now: float) -> None:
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


def _env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return default
    return v not in ("0", "false", "no", "off")


class DecayedFrequency(EvictionPolicy):
    """Evict the free block whose hash has the lowest decayed request count
    (LRFU, Lee et al. 2001), sparing blocks that waiting requests will need.

    A port of sim/policies.py (DecayedFrequency, and QueueDF for the queue
    protection); the two must make the same choice at every step.

    Count: every time an admission asks for a hash (each prompt block that
    could hit, hit or not), and when a hash is registered for the first time,
    its count becomes c * exp(-lam * dt) + 1, dt = seconds since its last
    update, lam = ln 2 / half_life. Counts are kept by hash, also after the
    block holding it is evicted, so popularity survives eviction. Comparing
    c * exp(-lam * (now - t)) is the same as comparing log c + lam * t, which
    does not change with time, so the free blocks sit in a heap (stale entries
    are skipped when popped).

    Queue protection: from the moment a request arrives until it is admitted
    (or leaves), the free blocks holding its prompt prefix are evicted only
    after every other free block.

    Inherit (KV_EVICT_DF_INHERIT=1, the default): a hash counted for the first
    time when it is registered (decode blocks; the last prompt block when the
    prompt is a multiple of the block size) starts with count 1 at its parent's
    time instead of now. Otherwise it can outrank its parent, the parent is evicted
    first and the child is left as an orphan no lookup can reach.

    Heap key: (protected, log c + lam * t, -chain position, push counter);
    the smallest is evicted. Blocks without a hash are always reused first.
    """

    name = "df"

    def __init__(
        self,
        blocks: list[KVCacheBlock],
        hash_block_size: int,
        half_life: float = 30.0,
        queue_protect: bool = True,
        inherit: bool = True,
    ):
        super().__init__(blocks, hash_block_size)
        half_life = float(half_life)
        if not half_life > 0:
            raise ValueError(f"KV_EVICT_HALF_LIFE must be > 0, got {half_life}")
        self.half_life = half_life
        self.lam = 0.0 if math.isinf(half_life) else math.log(2) / half_life
        self.queue_protect = queue_protect
        self.inherit = inherit
        self.blocks = blocks
        self.empty: OrderedDict[int, KVCacheBlock] = OrderedDict(
            (b.block_id, b) for b in blocks
        )
        self.f: dict[BlockHash, tuple[float, float]] = {}  # hash -> (count, t)
        self.heap: list[tuple[int, float, int, int, int]] = []
        self.entry: dict[int, tuple[int, float, int, int, int]] = {}
        self.counter = 0
        self.pending: dict[BlockHash, int] = {}  # hash -> waiting requests
        self.active: dict[str, list[BlockHash]] = {}  # request -> its hashes
        self.group_ids: set[int] = set()
        self.victims_protected = 0
        self._prune_at = max(1 << 16, 64 * len(blocks))

    @classmethod
    def from_env(
        cls, blocks: list[KVCacheBlock], hash_block_size: int
    ) -> "DecayedFrequency":
        half_life = float(os.environ.get("KV_EVICT_HALF_LIFE", "").strip() or 30)
        return cls(
            blocks,
            hash_block_size,
            half_life=half_life,
            queue_protect=_env_flag("KV_EVICT_QUEUE_PROTECT", True),
            inherit=_env_flag("KV_EVICT_DF_INHERIT", True),
        )

    def describe(self) -> str:
        return (
            f"df half_life={self.half_life:g}s queue_protect={int(self.queue_protect)}"
            f" inherit={int(self.inherit)}"
        )

    # --- counts ----------------------------------------------------------------
    def _bump(self, h: BlockHash, now: float) -> None:
        c, t0 = self.f.get(h, (0.0, now))
        self.f[h] = (c * math.exp(-self.lam * (now - t0)) + 1.0, now)

    def _key(self, h: BlockHash) -> float:
        v = self.f.get(h)
        if v is None:  # only after pruning
            v = (1.0, self.clock())
        return math.log(v[0]) + self.lam * v[1]

    def _chain(self, request: "Request") -> list[BlockHash]:
        """Prompt block hashes that an admission of `request` could hit."""
        hashes = request.block_hashes
        kmax = min((request.num_tokens - 1) // self.hash_block_size, len(hashes))
        return hashes[:kmax]

    def _maybe_prune(self, now: float) -> None:
        # Forget hashes untouched for 30 half-lives (count down by 2^-30).
        if self.lam == 0.0 or len(self.f) <= self._prune_at:
            return
        cutoff = now - 30 * self.half_life
        self.f = {
            h: v for h, v in self.f.items() if v[1] >= cutoff or h in self.pending
        }
        self._prune_at = max(self._prune_at, 2 * len(self.f))

    # --- heap --------------------------------------------------------------------
    def _push(self, block: KVCacheBlock) -> None:
        assert block.block_hash is not None
        h = get_block_hash(block.block_hash)
        n = block.block_hash_num_tokens
        pos = -1 if n is None else n // self.hash_block_size - 1
        self.counter += 1
        tup = (
            1 if self.pending.get(h) else 0,
            self._key(h),
            -pos,
            self.counter,
            block.block_id,
        )
        self.entry[block.block_id] = tup
        heapq.heappush(self.heap, tup)
        if len(self.heap) > 4 * len(self.blocks) + 1024:
            self.heap = list(self.entry.values())
            heapq.heapify(self.heap)

    def _repush(self, h: BlockHash) -> None:
        """Re-rank the free blocks holding hash h (its count or protection
        changed)."""
        if self.pool is None:
            return
        table = self.pool.cached_block_hash_to_block
        for gid in self.group_ids:
            for b in table.get_all_blocks(make_block_hash_with_group_id(h, gid)):
                if b.block_id in self.entry:
                    self._push(b)

    # --- queue interface ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.empty) + len(self.entry)

    def pop(self) -> KVCacheBlock:
        if self.empty:
            return self.empty.popitem(last=False)[1]
        while True:
            tup = heapq.heappop(self.heap)
            bid = tup[4]
            if self.entry.get(bid) is tup:
                del self.entry[bid]
                if tup[0]:
                    self.victims_protected += 1
                return self.blocks[bid]

    def remove(self, block: KVCacheBlock) -> None:
        if self.empty.pop(block.block_id, None) is None:
            del self.entry[block.block_id]  # its heap entry becomes stale

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in blocks:
            if b.block_hash is None:  # not expected from free_blocks
                self.empty[b.block_id] = b
            else:
                self._push(b)

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in reversed(blocks):
            self.empty[b.block_id] = b
            self.empty.move_to_end(b.block_id, last=False)

    def iter_free_blocks(self) -> Iterator[KVCacheBlock]:
        yield from self.empty.values()
        for tup in sorted(self.entry.values()):
            yield self.blocks[tup[4]]

    # --- hooks -------------------------------------------------------------------
    def on_register(
        self, block: KVCacheBlock, now: float, parent: BlockHash | None = None
    ) -> None:
        assert block.block_hash is not None
        self.group_ids.add(get_group_id(block.block_hash))
        h = get_block_hash(block.block_hash)
        if h not in self.f:  # e.g. output blocks; prompt blocks counted at admit
            pv = self.f.get(parent) if (self.inherit and parent is not None) else None
            if pv is not None:
                self.f[h] = (1.0, pv[1])  # never above its parent
            else:
                self._bump(h, now)

    def _release(self, request_id: str) -> list[BlockHash]:
        released = []
        for h in self.active.pop(request_id, ()):
            n = self.pending[h] - 1
            if n:
                self.pending[h] = n
            else:
                del self.pending[h]
                released.append(h)
        return released

    def on_arrive(self, request: "Request") -> None:
        if not self.queue_protect or request.request_id in self.active:
            return
        hashes = list(dict.fromkeys(self._chain(request)))
        self.active[request.request_id] = hashes
        for h in hashes:
            n = self.pending.get(h, 0) + 1
            self.pending[h] = n
            if n == 1:
                self._repush(h)

    def on_admit(self, request: "Request", num_hit_tokens: int, now: float) -> None:
        released = self._release(request.request_id)
        for h in self._chain(request):
            self._bump(h, now)
            self._repush(h)
        for h in released:  # no longer protected: re-rank
            self._repush(h)
        self._maybe_prune(now)

    def on_leave(self, request: "Request") -> None:
        for h in self._release(request.request_id):
            self._repush(h)

    def on_reset(self) -> None:
        for tup in sorted(self.entry.values()):
            self.empty[tup[4]] = self.blocks[tup[4]]
        self.entry.clear()
        self.heap.clear()
        self.f.clear()


class SegmentedLRU(EvictionPolicy):
    """Segmented LRU, a port of sim/policies.py SLRU (ghost=False).

    Free cached blocks are in one of two LRU queues: probation (never hit
    since they were filled) and protected (hit at least once). A freed block
    goes to the newest end of protected if it was hit, else of probation.
    Protected holds at most frac x (usable blocks); beyond that its oldest
    block is demoted to probation. Victims: blocks without a hash first, then
    the oldest of probation, then of protected. The hit count restarts when a
    block is reused for new data.
    """

    name = "slru"

    def __init__(
        self, blocks: list[KVCacheBlock], hash_block_size: int, frac: float = 0.75
    ):
        super().__init__(blocks, hash_block_size)
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"KV_EVICT_SLRU_FRAC must be in [0, 1], got {frac}")
        self.frac = frac
        self.blocks = blocks
        self.cap = int(frac * (len(blocks) - 1))  # block 0 is the null block
        self.empty: OrderedDict[int, None] = OrderedDict(
            (b.block_id, None) for b in blocks
        )
        self.prob: OrderedDict[int, None] = OrderedDict()
        self.prot: OrderedDict[int, None] = OrderedDict()
        self.where: dict[int, OrderedDict[int, None]] = {}
        self.hits: dict[int, int] = {}
        self.stats = {
            "victims_from_empty": 0,
            "victims_from_probation": 0,
            "victims_from_protected": 0,
            "demotions": 0,
        }

    @classmethod
    def from_env(
        cls, blocks: list[KVCacheBlock], hash_block_size: int
    ) -> "SegmentedLRU":
        frac = float(os.environ.get("KV_EVICT_SLRU_FRAC", "").strip() or 0.75)
        return cls(blocks, hash_block_size, frac=frac)

    def describe(self) -> str:
        return f"slru protected_frac={self.frac:g} cap={self.cap} blocks"

    def __len__(self) -> int:
        return len(self.empty) + len(self.prob) + len(self.prot)

    def pop(self) -> KVCacheBlock:
        for name, q in (
            ("empty", self.empty),
            ("probation", self.prob),
            ("protected", self.prot),
        ):
            if q:
                bid = q.popitem(last=False)[0]
                self.where.pop(bid, None)
                self.stats["victims_from_" + name] += 1
                return self.blocks[bid]
        raise ValueError("No free blocks available")

    def remove(self, block: KVCacheBlock) -> None:
        q = self.where.pop(block.block_id, None)
        del (self.empty if q is None else q)[block.block_id]

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in blocks:
            q = self.prot if self.hits.get(b.block_id, 0) > 0 else self.prob
            q[b.block_id] = None
            self.where[b.block_id] = q
        while len(self.prot) > self.cap:
            bid = self.prot.popitem(last=False)[0]
            self.stats["demotions"] += 1
            self.prob[bid] = None
            self.where[bid] = self.prob

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in reversed(blocks):
            self.empty[b.block_id] = None
            self.empty.move_to_end(b.block_id, last=False)
            self.where[b.block_id] = self.empty

    def iter_free_blocks(self) -> Iterator[KVCacheBlock]:
        for q in (self.empty, self.prob, self.prot):
            for bid in q:
                yield self.blocks[bid]

    def on_hit(self, block: KVCacheBlock) -> None:
        self.hits[block.block_id] = self.hits.get(block.block_id, 0) + 1

    def on_alloc(self, block: KVCacheBlock) -> None:
        self.hits[block.block_id] = 0

    def on_reset(self) -> None:
        for q in (self.prob, self.prot):
            for bid in q:
                self.empty[bid] = None
                self.where[bid] = self.empty
            q.clear()


class S3FIFO(EvictionPolicy):
    """S3-FIFO (Yang et al., SOSP'23) adapted to a free-block pool, a port of
    sim/policies.py S3FIFO.

    Queues of free blocks: small S, main M, plus a ghost list G of hashes
    recently evicted from S (as many as there are usable blocks). Each block
    has a hit counter capped at 3. A freed block goes to M if it belongs to
    M, else to S; a newly filled block belongs to M if its hash is in G.
    Victim: from S if S holds >= 10% of the usable blocks (or M is empty),
    else from M. Evicting from S: the oldest block moves to M if it was hit
    at least `threshold` times, else it is evicted and its hash goes to G.
    Evicting from M: the oldest block with hits > 0 gets another round
    (moved to the newest end, hits - 1); the first with 0 is evicted.
    """

    name = "s3fifo"

    def __init__(
        self, blocks: list[KVCacheBlock], hash_block_size: int, threshold: int = 1
    ):
        super().__init__(blocks, hash_block_size)
        if threshold < 1:
            raise ValueError(f"KV_EVICT_S3FIFO_THRESHOLD must be >= 1, got {threshold}")
        self.threshold = threshold
        self.blocks = blocks
        usable = len(blocks) - 1  # block 0 is the null block
        self.small_cap = max(1, int(0.1 * usable))
        self.ghost_cap = usable
        self.empty: OrderedDict[int, None] = OrderedDict(
            (b.block_id, None) for b in blocks
        )
        self.S: OrderedDict[int, None] = OrderedDict()
        self.M: OrderedDict[int, None] = OrderedDict()
        self.where: dict[int, OrderedDict[int, None]] = {}
        self.main: set[int] = set()
        self.freq: dict[int, int] = {}
        self.ghost: OrderedDict[object, None] = OrderedDict()
        self.stats = {
            "victims_from_small": 0,
            "victims_from_main": 0,
            "moved_to_main": 0,
            "ghost_hits": 0,
        }

    @classmethod
    def from_env(cls, blocks: list[KVCacheBlock], hash_block_size: int) -> "S3FIFO":
        t = int(os.environ.get("KV_EVICT_S3FIFO_THRESHOLD", "").strip() or 1)
        return cls(blocks, hash_block_size, threshold=t)

    def describe(self) -> str:
        return (
            f"s3fifo threshold={self.threshold} small_cap={self.small_cap} "
            f"ghost_cap={self.ghost_cap}"
        )

    def __len__(self) -> int:
        return len(self.empty) + len(self.S) + len(self.M)

    def _evict_small(self) -> int | None:
        while self.S:
            bid = self.S.popitem(last=False)[0]
            if self.freq.get(bid, 0) >= self.threshold:
                self.M[bid] = None
                self.where[bid] = self.M
                self.main.add(bid)
                self.stats["moved_to_main"] += 1
                continue
            del self.where[bid]
            h = self.blocks[bid].block_hash
            if h is not None:
                self.ghost[h] = None
                if len(self.ghost) > self.ghost_cap:
                    self.ghost.popitem(last=False)
            self.stats["victims_from_small"] += 1
            return bid
        return None

    def _evict_main(self) -> int | None:
        while self.M:
            bid = next(iter(self.M))
            f = self.freq.get(bid, 0)
            if f > 0:
                self.freq[bid] = f - 1
                self.M.move_to_end(bid)
                continue
            del self.M[bid]
            del self.where[bid]
            self.main.discard(bid)
            self.stats["victims_from_main"] += 1
            return bid
        return None

    def pop(self) -> KVCacheBlock:
        if self.empty:
            bid = self.empty.popitem(last=False)[0]
            self.where.pop(bid, None)
            return self.blocks[bid]
        bid = None
        if len(self.S) >= self.small_cap or not self.M:
            bid = self._evict_small()
        if bid is None:
            bid = self._evict_main()
        if bid is None:
            bid = self._evict_small()
        if bid is None:
            raise ValueError("No free blocks available")
        return self.blocks[bid]

    def remove(self, block: KVCacheBlock) -> None:
        q = self.where.pop(block.block_id, None)
        del (self.empty if q is None else q)[block.block_id]

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in blocks:
            q = self.M if b.block_id in self.main else self.S
            q[b.block_id] = None
            self.where[b.block_id] = q

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        for b in reversed(blocks):
            self.empty[b.block_id] = None
            self.empty.move_to_end(b.block_id, last=False)
            self.where[b.block_id] = self.empty

    def iter_free_blocks(self) -> Iterator[KVCacheBlock]:
        # approximate order (S3-FIFO's real order depends on the hit counters)
        for q in (self.empty, self.S, self.M):
            for bid in q:
                yield self.blocks[bid]

    def on_hit(self, block: KVCacheBlock) -> None:
        self.freq[block.block_id] = min(3, self.freq.get(block.block_id, 0) + 1)

    def on_alloc(self, block: KVCacheBlock) -> None:
        self.freq[block.block_id] = 0
        self.main.discard(block.block_id)

    def on_register(
        self, block: KVCacheBlock, now: float, parent: BlockHash | None = None
    ) -> None:
        h = block.block_hash
        if h in self.ghost:
            del self.ghost[h]
            self.main.add(block.block_id)
            self.stats["ghost_hits"] += 1

    def on_reset(self) -> None:
        for q in (self.S, self.M):
            for bid in q:
                self.empty[bid] = None
                self.where[bid] = self.empty
            q.clear()
        self.main.clear()
        self.ghost.clear()


POLICIES: dict[str, type[EvictionPolicy]] = {
    "lru_iface": LRUIface,
    "df": DecayedFrequency,
    "slru": SegmentedLRU,
    "s3fifo": S3FIFO,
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
    policy = cls.from_env(blocks, hash_block_size)
    logger.info("KV eviction policy: %s", policy.describe())
    return policy, policy
