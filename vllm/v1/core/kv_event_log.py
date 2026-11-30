# SPDX-License-Identifier: Apache-2.0
# HPML project: block-level event log for prefix-cache analysis.
#
# Off by default. Turn on with an environment variable before starting vLLM:
#     KV_EVENT_LOG=/path/to/events_{pid}.tsv
# "{pid}" (optional) is replaced by the process id.
#
# One tab-separated line per event:
#     t      seconds since the log was opened (monotonic clock)
#     ev     Q = admission lookup (extra = "prompt_tokens,hit_tokens")
#            A = block handed out by get_new_blocks
#            E = cached block evicted (its hash removed)
#            C = full block registered in the prefix cache
#            H = prefix-cache hit on a block (extra = free | shared)
#            F = block returned to the free queue (extra = tail | head)
#            R = whole prefix cache reset
#     req    request id the scheduler was working on ("-" if unknown)
#     blk    block id
#     pos    block position in the prompt chain (0 = first block), -1 if none
#     hash   first 8 bytes of the block hash in hex, "-" if none
#     extra  event-specific field (see above)
import atexit
import os
import time
from multiprocessing import util as _mp_util

HEADER = "t\tev\treq\tblk\tpos\thash\textra\n"
_LOGS: dict[str, "KVEventLog"] = {}


def short_hash(h: bytes | None) -> str:
    return "-" if h is None else h[:8].hex()


class KVEventLog:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "w", buffering=1 << 20)  # 1 MiB write buffer
        self.t0 = time.monotonic()
        self.req = "-"
        self.n = 0
        self._last_flush = self.t0
        self.f.write(
            f"# kv_event_log v1 pid={os.getpid()} t0_wall={time.time():.6f}\n"
        )
        self.f.write(HEADER)
        # atexit covers normal exits; the multiprocessing finalizer covers
        # vLLM's engine-core child process, which may exit without atexit.
        atexit.register(self.close)
        _mp_util.Finalize(None, self.close, exitpriority=100)

    def emit(self, ev: str, blk: int, pos: int, h: str, extra: str = "") -> None:
        if self.f is None:
            return
        now = time.monotonic()
        self.f.write(
            f"{now - self.t0:.6f}\t{ev}\t{self.req}\t{blk}\t{pos}\t{h}\t{extra}\n"
        )
        self.n += 1
        if now - self._last_flush > 1.0:  # never lose more than ~1 s of events
            self.f.flush()
            self._last_flush = now

    def flush(self) -> None:
        if self.f is not None:
            self.f.flush()

    def close(self) -> None:
        if self.f is not None:
            self.f.flush()
            self.f.close()
            self.f = None


def get_event_log() -> KVEventLog | None:
    """Return this process's event log, or None when KV_EVENT_LOG is unset."""
    path = os.environ.get("KV_EVENT_LOG")
    if not path:
        return None
    path = path.replace("{pid}", str(os.getpid()))
    log = _LOGS.get(path)
    if log is None:
        log = _LOGS[path] = KVEventLog(path)
    return log
