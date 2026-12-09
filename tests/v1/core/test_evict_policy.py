# SPDX-License-Identifier: Apache-2.0
# HPML Phase 6.1: the pluggable eviction-policy interface.
#
# - KV_EVICT_POLICY unset / "lru": the original FreeKVCacheBlockQueue, no policy.
# - "lru_iface" (LRU rewritten on the interface) must behave exactly like the
#   original queue under a random workload: same hits, same blocks, same free
#   order after every step. That shows the interface and its hooks change
#   nothing by themselves.
# - The hooks fire where the interface says they do.
import random

import pytest

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.distributed.kv_events import MEDIUM_CPU
from vllm.utils.hashing import sha256
from vllm.v1.core import evict_policy
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.request import RequestStatus

BS = 16


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def new_manager(monkeypatch, policy, num_blocks=24):
    if policy is None:
        monkeypatch.delenv(evict_policy.POLICY_ENV, raising=False)
    else:
        monkeypatch.setenv(evict_policy.POLICY_ENV, policy)
    return make_kv_cache_manager(
        make_kv_cache_config(BS, num_blocks),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=BS,
    )


def free_ids(manager):
    return [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ]


def admit(manager, req):
    computed, num_computed, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req, req.num_tokens - num_computed, num_computed, computed
    )
    if blocks is not None:
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens = req.num_tokens
    return num_computed, blocks


def check_invariants(manager):
    pool = manager.block_pool
    ids = free_ids(manager)
    assert len(ids) == len(set(ids)) == pool.get_num_free_blocks()
    free = set(ids)
    for b in pool.blocks[1:]:  # block 0 is the null block
        # a block is free exactly when nobody uses it
        assert (b.ref_cnt == 0) == (b.block_id in free)
        if b.block_hash is not None:
            assert pool.cached_block_hash_to_block.contain(b.block_hash, b.block_id)


@pytest.mark.parametrize("value", [None, "", "lru", " LRU "])
def test_default_is_the_original_queue(monkeypatch, value):
    m = new_manager(monkeypatch, value)
    assert type(m.block_pool.free_block_queue) is FreeKVCacheBlockQueue
    assert m.block_pool.evict_policy is None


def test_unknown_policy_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="valid"):
        new_manager(monkeypatch, "nope")


def test_cpu_pool_keeps_the_queue(monkeypatch):
    monkeypatch.setenv(evict_policy.POLICY_ENV, "lru_iface")
    pool = BlockPool(
        num_gpu_blocks=8, enable_caching=True, hash_block_size=BS, medium=MEDIUM_CPU
    )
    assert type(pool.free_block_queue) is FreeKVCacheBlockQueue
    assert pool.evict_policy is None


def test_lru_iface_is_selected(monkeypatch):
    m = new_manager(monkeypatch, "lru_iface")
    assert isinstance(m.block_pool.free_block_queue, evict_policy.LRUIface)
    assert m.block_pool.evict_policy is m.block_pool.free_block_queue
    # block 0 became the null block, as with the original queue
    assert m.block_pool.null_block.block_id == 0
    assert m.block_pool.get_num_free_blocks() == 23


@pytest.mark.parametrize("seed", range(5))
def test_lru_iface_queue_ops_match(seed):
    """Random queue operations on both structures give the same order."""
    rng = random.Random(seed)
    a_blocks = [KVCacheBlock(i) for i in range(40)]
    b_blocks = [KVCacheBlock(i) for i in range(40)]
    a = FreeKVCacheBlockQueue(a_blocks)
    b = evict_policy.LRUIface(b_blocks, BS)
    used: list[int] = []
    for _ in range(3000):
        r = rng.random()
        free = [x.block_id for x in a.get_all_free_blocks()]
        if r < 0.35 and free:
            n = rng.randint(1, min(4, len(free)))
            got_a = [x.block_id for x in a.popleft_n(n)]
            got_b = [x.block_id for x in b.popleft_n(n)]
            assert got_a == got_b
            used += got_a
        elif r < 0.5 and free:
            i = rng.choice(free)
            a.remove(a_blocks[i])
            b.remove(b_blocks[i])
            used.append(i)
        elif used:
            rng.shuffle(used)
            n = rng.randint(1, min(4, len(used)))
            back, used = used[:n], used[n:]
            if rng.random() < 0.5:
                a.append_n([a_blocks[i] for i in back])
                b.append_n([b_blocks[i] for i in back])
            else:
                a.prepend_n([a_blocks[i] for i in back])
                b.prepend_n([b_blocks[i] for i in back])
        assert [x.block_id for x in a.get_all_free_blocks()] == [
            x.block_id for x in b.get_all_free_blocks()
        ]
        assert a.num_free_blocks == b.num_free_blocks


@pytest.mark.parametrize("policy", [None, "lru_iface"])
def test_evict_order_of_test_evict(monkeypatch, policy):
    """The scenario of vLLM's own test_evict, with its expected free order."""
    m = new_manager(monkeypatch, policy, num_blocks=11)
    req0 = make_request("0", list(range(5 * 16 + 7)), BS, sha256)
    _, blocks = admit(m, req0)
    assert len(blocks.blocks[0]) == 6
    req1 = make_request("1", list(range(5 * 16 + 7, 5 * 16 + 7 + 3 * 16)), BS, sha256)
    _, blocks = admit(m, req1)
    assert len(blocks.blocks[0]) == 3
    assert m.block_pool.get_num_free_blocks() == 1
    m.free(req0)
    assert free_ids(m) == [6, 10, 5, 4, 3, 2, 1]
    m.free(req1)
    assert free_ids(m) == [6, 10, 5, 4, 3, 2, 1, 9, 8, 7]
    req2 = make_request("2", list(range(2 * 16 + 3)), BS, sha256)
    num_computed, blocks = admit(m, req2)
    assert num_computed == 2 * 16
    assert blocks.get_block_ids() == ([6],)
    assert m.block_pool.get_num_free_blocks() == 7


def run_workload(manager, seed, steps=600):
    """Random requests over shared, skewed prefixes: they arrive, wait in a
    FIFO queue (head admitted when it fits), decode and finish. Returns a full
    trace."""
    rng = random.Random(seed)
    docs = [
        [rng.randrange(1, 5000) for _ in range(rng.randint(1, 5) * BS)]
        for _ in range(10)
    ]
    weights = [1.0 / (i + 1) for i in range(len(docs))]
    running, waiting, trace, rid = [], [], [], 0
    for _ in range(steps):
        if rng.random() < 0.5:  # an arrival
            doc = rng.choices(docs, weights)[0]
            prompt = doc + [rng.randrange(1, 5000) for _ in range(rng.randint(0, 40))]
            req = make_request(str(rid), prompt, BS, sha256)
            rid += 1
            manager.on_request_arrival(req)
            waiting.append(req)
        r = rng.random()
        if running and (r < 0.3 or len(running) > 5):
            req = running.pop(rng.randrange(len(running)))
            manager.free(req)
            trace.append(("free", req.request_id))
        elif running and r < 0.55:
            req = rng.choice(running)
            req.append_output_token_ids(rng.randrange(1, 5000))
            blocks = manager.allocate_slots(req, 1)
            if blocks is not None:
                req.num_computed_tokens += 1
            trace.append(
                (
                    "decode",
                    req.request_id,
                    blocks is not None,
                    None if blocks is None else blocks.get_block_ids(),
                )
            )
        elif waiting:
            req = waiting[0]
            num_computed, blocks = admit(manager, req)
            if blocks is not None:
                running.append(waiting.pop(0))
            trace.append(
                (
                    "admit",
                    req.request_id,
                    num_computed,
                    None if blocks is None else manager.get_block_ids(req.request_id),
                )
            )
        trace.append(tuple(free_ids(manager)))
        check_invariants(manager)
    return trace


@pytest.mark.parametrize("seed", range(5))
def test_lru_iface_matches_the_original(monkeypatch, seed):
    native = run_workload(new_manager(monkeypatch, None), seed)
    iface = run_workload(new_manager(monkeypatch, "lru_iface"), seed)
    for i, (a, b) in enumerate(zip(native, iface)):
        assert a == b, f"step {i}: {a} != {b}"
    assert len(native) == len(iface)
    # the workload really exercised hits, evictions and rejections
    admits = [t for t in native if t and t[0] == "admit"]
    assert any(t[2] > 0 for t in admits)
    assert any(t[3] is None for t in admits)


class Recorder(evict_policy.LRUIface):
    name = "recorder"

    def __init__(self, blocks, hash_block_size):
        super().__init__(blocks, hash_block_size)
        self.calls = []

    def on_hit(self, block):
        self.calls.append(("hit", block.block_id))

    def on_alloc(self, block):
        self.calls.append(("alloc", block.block_id))

    def on_register(self, block, now, parent=None):
        self.calls.append(("register", block.block_id))

    def on_admit(self, request, num_hit_tokens, now):
        self.calls.append(("admit", request.request_id, num_hit_tokens))

    def on_arrive(self, request):
        self.calls.append(("arrive", request.request_id))

    def on_leave(self, request):
        self.calls.append(("leave", request.request_id))

    def on_reset(self):
        self.calls.append(("reset",))


def test_hooks(monkeypatch):
    monkeypatch.setitem(evict_policy.POLICIES, "recorder", Recorder)
    m = new_manager(monkeypatch, "recorder", num_blocks=11)
    pol = m.block_pool.evict_policy
    prompt = list(range(3 * 16 + 5))  # 3 full blocks + 1 partial

    req0 = make_request("0", prompt, BS, sha256)
    m.on_request_arrival(req0)
    admit(m, req0)
    assert pol.calls == [
        ("arrive", "0"),
        ("admit", "0", 0),
        ("alloc", 1),
        ("alloc", 2),
        ("alloc", 3),
        ("alloc", 4),
        ("register", 1),
        ("register", 2),
        ("register", 3),
    ]

    # decode of a running request: allocation only when a block fills, no admit
    pol.calls.clear()
    for t in range(11):
        req0.append_output_token_ids(7000 + t)
        assert m.allocate_slots(req0, 1) is not None
        req0.num_computed_tokens += 1
    assert pol.calls == [("register", 4)]

    pol.calls.clear()
    m.free(req0)
    assert pol.calls == [("leave", "0")]

    # same prompt again: the 3 full blocks hit (they were free)
    pol.calls.clear()
    req1 = make_request("1", prompt, BS, sha256)
    admit(m, req1)
    assert pol.calls[0] == ("admit", "1", 3 * 16)
    assert pol.calls[1:4] == [("hit", 1), ("hit", 2), ("hit", 3)]
    assert [c[0] for c in pol.calls[4:]] == ["alloc"]

    # a request that does not fit: no admit
    pol.calls.clear()
    big = make_request("2", list(range(10000, 10000 + 20 * 16)), BS, sha256)
    assert admit(m, big)[1] is None
    assert pol.calls == []

    m.free(req1)
    pol.calls.clear()
    assert m.block_pool.reset_prefix_cache()
    assert pol.calls == [("reset",)]


# --- Phase 6.2: decayed frequency (df) with queue protection ------------------


def df_manager(monkeypatch, num_blocks, half_life="30", queue="1"):
    monkeypatch.setenv("KV_EVICT_HALF_LIFE", half_life)
    monkeypatch.setenv("KV_EVICT_QUEUE_PROTECT", queue)
    return new_manager(monkeypatch, "df", num_blocks=num_blocks)


def one_block_prompt(token):
    """One full block (cacheable, can hit) + one token in a partial block."""
    return [token] * BS + [token + 1]


def run_and_free(manager, rid, prompt):
    req = make_request(rid, prompt, BS, sha256)
    manager.on_request_arrival(req)
    num_computed, blocks = admit(manager, req)
    assert blocks is not None
    manager.free(req)
    return num_computed


@pytest.mark.parametrize(
    "half_life,queue,expect",
    [
        ("", "", "df half_life=30s queue_protect=1 inherit=1"),
        ("10", "0", "df half_life=10s queue_protect=0 inherit=1"),
        ("inf", "1", "df half_life=infs queue_protect=1 inherit=1"),
    ],
)
def test_df_parameters(monkeypatch, half_life, queue, expect):
    m = df_manager(monkeypatch, 8, half_life, queue)
    pol = m.block_pool.evict_policy
    assert isinstance(pol, evict_policy.DecayedFrequency)
    assert pol.describe() == expect
    assert pol.pool is m.block_pool


def test_df_rejects_bad_half_life(monkeypatch):
    with pytest.raises(ValueError, match="HALF_LIFE"):
        df_manager(monkeypatch, 8, "0")


@pytest.mark.parametrize("policy", [None, "df", "slru", "s3fifo"])
def test_df_keeps_the_popular_block(monkeypatch, policy):
    # 4 usable blocks. x is asked for twice, y once; then z needs 3 blocks
    # (2 empty + 1 eviction); then x is asked for again. Every policy but LRU
    # keeps x (df: higher count; slru: x was hit, so it is protected; s3fifo:
    # x was hit, so it moves to main and y is evicted from small).
    if policy == "df":
        m = df_manager(monkeypatch, 5)
    else:
        m = new_manager(monkeypatch, policy, num_blocks=5)
    x, y = one_block_prompt(100), one_block_prompt(200)
    assert run_and_free(m, "x1", x) == 0
    assert run_and_free(m, "x2", x) == BS
    assert run_and_free(m, "y1", y) == 0
    run_and_free(m, "z", [300] * (2 * BS) + [301])
    hit = run_and_free(m, "x3", x)
    # LRU evicts x (freed before y); df evicts y (asked for once, x twice)
    assert hit == (0 if policy is None else BS)


@pytest.mark.parametrize("queue", ["1", "0"])
def test_df_queue_protection(monkeypatch, queue):
    # a is asked for twice, b once. A request for b arrives and waits while z
    # takes 3 blocks (2 empty + 1 eviction). Plain df would evict b (lower
    # count); with queue protection b is spared and a goes instead.
    m = df_manager(monkeypatch, 5, queue=queue)
    a, b = one_block_prompt(100), one_block_prompt(200)
    run_and_free(m, "a1", a)
    run_and_free(m, "a2", a)
    run_and_free(m, "b1", b)
    w = make_request("w", b, BS, sha256)
    m.on_request_arrival(w)  # waits
    run_and_free(m, "z", [300] * (2 * BS) + [301])
    num_computed, _ = admit(m, w)
    pol = m.block_pool.evict_policy
    if queue == "1":
        assert num_computed == BS
        assert pol.victims_protected == 0
        assert not pol.pending and not pol.active  # released at admission
    else:
        assert num_computed == 0


def test_df_protection_released_when_request_leaves(monkeypatch):
    m = df_manager(monkeypatch, 8)
    pol = m.block_pool.evict_policy
    run_and_free(m, "b1", one_block_prompt(200))
    w = make_request("w", one_block_prompt(200), BS, sha256)
    m.on_request_arrival(w)
    assert pol.pending and "w" in pol.active
    m.free(w)  # aborted while waiting
    assert not pol.pending and not pol.active


def test_df_counts_decay(monkeypatch):
    m = df_manager(monkeypatch, 8, half_life="10")
    pol = m.block_pool.evict_policy
    t = [100.0]
    pol.clock = lambda: t[0]
    h = b"h" * 32
    pol._bump(h, 100.0)
    pol._bump(h, 110.0)  # one half-life later: 1 * 0.5 + 1
    assert pol.f[h] == pytest.approx((1.5, 110.0))
    # comparing keys = comparing counts decayed to the same moment
    g = b"g" * 32
    pol._bump(g, 120.0)  # count 1 at t=120; h's count is 0.75 then
    assert pol._key(g) > pol._key(h)


@pytest.mark.parametrize(
    "half_life,queue",
    [("2", "1"), ("30", "1"), ("30", "0"), ("inf", "1"), ("30n", "1")],
)
@pytest.mark.parametrize("seed", range(3))
def test_df_random_workload_invariants(monkeypatch, half_life, queue, seed):
    if half_life.endswith("n"):  # without inherit
        monkeypatch.setenv("KV_EVICT_DF_INHERIT", "0")
        half_life = half_life[:-1]
    m = df_manager(monkeypatch, 24, half_life, queue)
    trace = run_workload(m, seed)  # checks the invariants after every step
    admits = [t for t in trace if t and t[0] == "admit"]
    assert any(t[2] > 0 for t in admits)
    pol = m.block_pool.evict_policy
    assert len(pol.heap) <= 4 * len(pol.blocks) + 1024 + 1


# --- Phase 6.3: segmented LRU and S3-FIFO --------------------------------------


@pytest.mark.parametrize(
    "policy,env,expect",
    [
        ("slru", {}, "slru protected_frac=0.75 cap=11 blocks"),
        ("slru", {"KV_EVICT_SLRU_FRAC": "0.5"}, "slru protected_frac=0.5 cap=7 blocks"),
        ("s3fifo", {}, "s3fifo threshold=1 small_cap=1 ghost_cap=15"),
        (
            "s3fifo",
            {"KV_EVICT_S3FIFO_THRESHOLD": "2"},
            "s3fifo threshold=2 small_cap=1 ghost_cap=15",
        ),
    ],
)
def test_slru_s3fifo_parameters(monkeypatch, policy, env, expect):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    m = new_manager(monkeypatch, policy, num_blocks=16)
    assert m.block_pool.evict_policy.describe() == expect


@pytest.mark.parametrize(
    "policy,env",
    [
        ("slru", {"KV_EVICT_SLRU_FRAC": "1.5"}),
        ("s3fifo", {"KV_EVICT_S3FIFO_THRESHOLD": "0"}),
    ],
)
def test_slru_s3fifo_reject_bad_parameters(monkeypatch, policy, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError):
        new_manager(monkeypatch, policy, num_blocks=16)


def test_slru_demotes_beyond_the_cap(monkeypatch):
    # cap = int(0.25 * 4) = 1 protected block: of two hit blocks, the older
    # is demoted to probation and is evicted before the newer one.
    monkeypatch.setenv("KV_EVICT_SLRU_FRAC", "0.25")
    m = new_manager(monkeypatch, "slru", num_blocks=5)
    pol = m.block_pool.evict_policy
    a, b = one_block_prompt(100), one_block_prompt(200)
    run_and_free(m, "a1", a)
    run_and_free(m, "a2", a)  # a hit
    run_and_free(m, "b1", b)
    run_and_free(m, "b2", b)  # b hit
    assert pol.stats["demotions"] == 1
    assert len(pol.prot) == 1
    run_and_free(m, "z", [300] * (2 * BS) + [301])  # 1 eviction
    assert run_and_free(m, "b3", b) == BS  # b (protected) survived
    assert run_and_free(m, "a3", a) == 0  # a (demoted) was evicted


def test_s3fifo_ghost_sends_recomputed_content_to_main(monkeypatch):
    m = new_manager(monkeypatch, "s3fifo", num_blocks=5)
    pol = m.block_pool.evict_policy
    x, y = one_block_prompt(100), one_block_prompt(200)
    run_and_free(m, "x1", x)
    run_and_free(m, "x2", x)
    run_and_free(m, "y1", y)
    run_and_free(m, "z", [300] * (2 * BS) + [301])  # evicts y from small
    assert pol.stats["victims_from_small"] == 1 and len(pol.ghost) == 1
    req = make_request("y2", y, BS, sha256)
    num_computed, blocks = admit(m, req)
    assert num_computed == 0  # y was evicted ...
    assert pol.stats["ghost_hits"] == 1  # ... but its hash was in the ghost list
    assert blocks.get_block_ids()[0][0] in pol.main


@pytest.mark.parametrize(
    "policy,env",
    [
        ("slru", {}),
        ("slru", {"KV_EVICT_SLRU_FRAC": "0.25"}),
        ("s3fifo", {}),
        ("s3fifo", {"KV_EVICT_S3FIFO_THRESHOLD": "2"}),
    ],
)
@pytest.mark.parametrize("seed", range(3))
def test_slru_s3fifo_random_workload_invariants(monkeypatch, policy, env, seed):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    m = new_manager(monkeypatch, policy, num_blocks=24)
    trace = run_workload(m, seed)  # checks the invariants after every step
    admits = [t for t in trace if t and t[0] == "admit"]
    assert any(t[2] > 0 for t in admits)
    pol = m.block_pool.evict_policy
    if policy == "slru":
        assert len(pol.prot) <= pol.cap
    else:
        assert len(pol.ghost) <= pol.ghost_cap


# --- Phase 6.4b: decayed frequency, children never outrank their parents -------


def preempt_scenario(monkeypatch, policy, env=None):
    """Two 5-token requests (block size 2) fill the 6 blocks; their third block
    fills during decode. One more token for the first needs a block: the second
    is preempted, its 3 blocks are freed, one of them is evicted. Returns the
    tokens the second request hits when it comes back (vLLM's own
    test_kv_connector_handles_preemption, without the connector)."""
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    if policy is None:
        monkeypatch.delenv(evict_policy.POLICY_ENV, raising=False)
    else:
        monkeypatch.setenv(evict_policy.POLICY_ENV, policy)
    m = make_kv_cache_manager(
        make_kv_cache_config(2, 7),
        max_model_len=64,
        enable_caching=True,
        hash_block_size=2,
    )
    rs = [
        make_request(str(i), [10 * i + j for j in range(5)], 2, sha256)
        for i in range(2)
    ]
    for r in rs:
        m.on_request_arrival(r)
        comp, n, _ = m.get_computed_blocks(r)
        assert m.allocate_slots(r, 5 - n, n, comp) is not None
        r.status = RequestStatus.RUNNING
        r.num_computed_tokens = 5
    for r in rs:
        r.append_output_token_ids(1000)
        assert m.allocate_slots(r, 1) is not None
        r.num_computed_tokens += 1
    r0, r1 = rs
    r0.append_output_token_ids(1000)
    assert m.allocate_slots(r0, 1) is None
    m.free(r1)
    r1.status = RequestStatus.PREEMPTED
    r1.num_computed_tokens = 0
    assert m.allocate_slots(r0, 1) is not None
    return m.get_computed_blocks(r1)[1]


@pytest.mark.parametrize(
    "policy,env,hit",
    [
        (None, None, 4),
        ("slru", None, 4),
        ("s3fifo", None, 4),
        ("df", None, 4),  # inherit is the default
        # without inherit the decode block outranks its parent: an orphan
        ("df", {"KV_EVICT_DF_INHERIT": "0"}, 2),
        ("df", {"KV_EVICT_DF_INHERIT": "1"}, 4),
        ("df", {"KV_EVICT_DF_INHERIT": "1", "KV_EVICT_HALF_LIFE": "inf"}, 4),
    ],
)
def test_preempted_request_keeps_its_prefix(monkeypatch, policy, env, hit):
    assert preempt_scenario(monkeypatch, policy, env) == hit


def test_df_inherit_starts_a_new_hash_at_its_parents_time(monkeypatch):
    monkeypatch.setenv("KV_EVICT_DF_INHERIT", "1")
    m = df_manager(monkeypatch, 8)
    pol = m.block_pool.evict_policy
    parent, child, orphan = b"p" * 32, b"c" * 32, b"o" * 32
    pol._bump(parent, 100.0)
    pol._bump(parent, 105.0)
    blk = KVCacheBlock(99)
    blk.set_block_hash(make_block_hash_with_group_id(child, 0), 4)
    pol.on_register(blk, 140.0, parent)
    assert pol.f[child] == (1.0, 105.0)  # count 1 at the parent's time
    assert pol._key(child) < pol._key(parent)
    blk2 = KVCacheBlock(98)
    blk2.set_block_hash(make_block_hash_with_group_id(orphan, 0), 4)
    pol.on_register(blk2, 150.0, None)  # no parent known: counted now
    assert pol.f[orphan] == (1.0, 150.0)
