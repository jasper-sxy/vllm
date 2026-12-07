# SPDX-License-Identifier: Apache-2.0
# HPML Phase 4.2: the block event log replays test_evict's scenario.
import csv

import pytest

from vllm.utils.hashing import sha256
from vllm.v1.core import kv_event_log
from vllm.v1.core.kv_cache_utils import init_none_hash

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)


def read_events(path):
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows, delimiter="\t"))


def pick(events, ev, req=None):
    return [
        (int(e["blk"]), int(e["pos"]), e["extra"])
        for e in events
        if e["ev"] == ev and (req is None or e["req"] == req)
    ]


@pytest.fixture(autouse=True)
def _init_hash():
    # test_prefix_caching does this in its own autouse fixture, which does
    # not apply to other test files.
    init_none_hash(sha256)


@pytest.fixture
def manager(tmp_path, monkeypatch):
    path = tmp_path / "events.tsv"
    monkeypatch.setenv("KV_EVENT_LOG", str(path))
    kv_event_log._LOGS.clear()
    block_size = 16
    m = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    assert m.block_pool.evlog is not None
    yield m, path
    m.block_pool.evlog.close()
    kv_event_log._LOGS.clear()


def admit(manager, req, num_new_tokens):
    computed, num_computed, _ = manager.get_computed_blocks(req)
    manager.record_prefix_cache_stats(req, num_computed)
    blocks = manager.allocate_slots(
        req, num_new_tokens, len(computed.blocks[0]) * 16, computed
    )
    assert blocks is not None
    return blocks


def test_event_log_follows_test_evict(manager):
    manager, path = manager

    # Same three requests as test_evict, then one more needing 3 new blocks.
    req0 = make_request("0", list(range(5 * 16 + 7)), 16, sha256)
    admit(manager, req0, 5 * 16 + 7)
    req1 = make_request("1", list(range(87, 87 + 3 * 16)), 16, sha256)
    admit(manager, req1, 3 * 16)
    manager.free(req0)
    manager.free(req1)
    req2 = make_request("2", list(range(2 * 16 + 3)), 16, sha256)
    admit(manager, req2, 3)
    req3 = make_request("3", list(range(1000, 1000 + 3 * 16)), 16, sha256)
    admit(manager, req3, 3 * 16)

    manager.block_pool.evlog.flush()
    ev = read_events(path)

    # Allocation: req0 gets 1-6, req1 gets 7-9, req2 gets 6, req3 gets 10, 5, 4.
    assert [b for b, _, _ in pick(ev, "A", "0")] == [1, 2, 3, 4, 5, 6]
    assert [b for b, _, _ in pick(ev, "A", "1")] == [7, 8, 9]
    assert [b for b, _, _ in pick(ev, "A", "2")] == [6]
    assert [b for b, _, _ in pick(ev, "A", "3")] == [10, 5, 4]

    # Registration: only full blocks get a hash, with their chain position.
    assert [(b, p) for b, p, _ in pick(ev, "C", "0")] == [
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 3),
        (5, 4),
    ]
    assert [(b, p) for b, p, _ in pick(ev, "C", "1")] == [(7, 0), (8, 1), (9, 2)]

    # Free: partial block 6 goes to the head, cached blocks to the tail.
    assert pick(ev, "F", "0") == [
        (6, -1, "head"),
        (5, 4, "tail"),
        (4, 3, "tail"),
        (3, 2, "tail"),
        (2, 1, "tail"),
        (1, 0, "tail"),
    ]

    # Hit: req2 reuses blocks 1 and 2 straight from the free queue.
    assert pick(ev, "H", "2") == [(1, 0, "free"), (2, 1, "free")]

    # Eviction: req3 overwrites block 5 and 4 (req0's tail, positions 4 and 3).
    assert [(b, p) for b, p, _ in pick(ev, "E")] == [(5, 4), (4, 3)]
    assert [e["req"] for e in ev if e["ev"] == "E"] == ["3", "3"]

    # Admission records match what the scheduler reports to /metrics.
    assert [(e["req"], e["extra"]) for e in ev if e["ev"] == "Q"] == [
        ("0", "87,0,0"),
        ("1", "48,0,0"),
        ("2", "35,32,0"),
        ("3", "48,0,0"),
    ]

    # Hashes line up: the evicted hash of block 5 is the one registered for it.
    c5 = [
        e["hash"] for e in ev if e["ev"] == "C" and e["blk"] == "5" and e["req"] == "0"
    ]
    e5 = [e["hash"] for e in ev if e["ev"] == "E" and e["blk"] == "5"]
    assert c5 == e5 and c5[0] != "-"

    # After eviction block 5 is rewritten by req3 and registered again,
    # now as position 1 of req3's prompt, with a different hash.
    assert [(b, p) for b, p, _ in pick(ev, "C", "3")] == [(10, 0), (5, 1), (4, 2)]
    c5_new = [
        e["hash"] for e in ev if e["ev"] == "C" and e["blk"] == "5" and e["req"] == "3"
    ]
    assert c5_new[0] != c5[0]


def test_event_log_off_by_default(monkeypatch):
    monkeypatch.delenv("KV_EVENT_LOG", raising=False)
    m = make_kv_cache_manager(
        make_kv_cache_config(16, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=16,
    )
    assert m.block_pool.evlog is None


def test_arrival_admission_release_lines_and_background_flush(manager):
    """Phase 6: W (arrived), D (admission decided, before its hits), X
    (released, even when no block becomes free), and the file is on disk
    without an explicit flush or close."""
    import time

    manager, path = manager
    prompt = list(range(2 * 16 + 3))
    a = make_request("a", prompt, 16, sha256)
    manager.on_request_arrival(a)
    admit(manager, a, len(prompt))
    b = make_request("b", prompt, 16, sha256)  # shares a's 2 full blocks
    manager.on_request_arrival(b)
    admit(manager, b, 3)
    manager.free(b)  # its 2 shared blocks stay in use; only its own block frees
    time.sleep(1.2)  # the background thread flushes every 0.5 s
    ev = read_events(path)
    rows = [(e["ev"], e["req"], e["extra"]) for e in ev if e["ev"] in "WDX"]
    assert rows == [
        ("W", "a", "35"),
        ("D", "a", "35,0"),
        ("W", "b", "35"),
        ("D", "b", "35,32"),
        ("X", "b", ""),
    ]
    # b's D comes before its hits
    order = [e["ev"] for e in ev if e["req"] == "b"]
    assert order.index("D") < order.index("H")
    # the release of a request whose blocks are all still shared is visible
    manager.free(a)
    c = make_request("c", prompt, 16, sha256)
    admit(manager, c, 3)
    d = make_request("d", prompt, 16, sha256)
    admit(manager, d, 3)
    manager.free(d)  # d only had shared blocks plus its partial one
    manager.block_pool.evlog.flush()
    ev = read_events(path)
    assert [e["ev"] for e in ev if e["req"] == "d"].count("X") == 1
