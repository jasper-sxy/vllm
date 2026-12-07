# SPDX-License-Identifier: Apache-2.0
# HPML project: block-level event log for prefix-cache analysis.
#
# Off by default. Turn on with an environment variable before starting vLLM:
#     KV_EVENT_LOG=/path/to/events_{pid}.tsv
# "{pid}" (optional) is replaced by the process id.
#
# One tab-separated line per event:
#     t      seconds since the log was opened (monotonic clock, 1 us resolution)
#     ev     W = request arrived and is waiting (extra = "prompt_tokens")
#            D = admission decided, before its hits are touched
#                (extra = "tokens,hit_tokens")
#            Q = admission lookup statistics (extra = "tokens,hit_tokens,preempted")
#            A = block handed out by get_new_blocks
#            E = cached block evicted (its hash removed)
#            C = full block registered in the prefix cache
#            H = prefix-cache hit on a block (extra = free | shared)
#            X = request released its blocks (finished or preempted); its F
#                lines follow, one per block that became free
#            F = block returned to the free queue (extra = tail | head)
#            R = whole prefix cache reset
#     req    request id the scheduler was working on ("-" if unknown)
#     blk    block id
#     pos    block position in the prompt chain (0 = first block), -1 if none
#     hash   first 8 bytes of the block hash in hex, "-" if none
#     extra  event-specific field (see above)
#
# A background thread flushes the file every 0.5 s, so the log is complete on
# disk shortly after the server goes idle, even if the engine process is
# killed at shutdown. An eviction policy reads its clock from now() so that the
# times it uses are exactly the times written in the log (Phase 6).
import atexit
import os
import threading
import time
from multiprocessing import util as _mp_util

HEADER = "t\tev\treq\tblk\tpos\thash\textra\n"
FLUSH_INTERVAL_S = 0.5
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
        self._lock = threading.Lock()
        self._dirty = False
        self.f.write(f"# kv_event_log v2 pid={os.getpid()} t0_wall={time.time():.6f}\n")
        self.f.write(HEADER)
        # atexit covers normal exits; the multiprocessing finalizer covers
        # vLLM's engine-core child process, which may exit without atexit.
        atexit.register(self.close)
        _mp_util.Finalize(None, self.close, exitpriority=100)
        self._flusher = threading.Thread(
            target=self._flush_loop, name="kv-event-log-flush", daemon=True
        )
        self._flusher.start()

    def now(self) -> float:
        """Current log time, rounded exactly as it is written."""
        return round(time.monotonic() - self.t0, 6)

    def emit(
        self,
        ev: str,
        blk: int,
        pos: int,
        h: str,
        extra: str = "",
        t: float | None = None,
    ) -> None:
        if t is None:
            t = time.monotonic() - self.t0
        line = f"{t:.6f}\t{ev}\t{self.req}\t{blk}\t{pos}\t{h}\t{extra}\n"
        with self._lock:
            if self.f is None:
                return
            self.f.write(line)
            self.n += 1
            self._dirty = True

    def _flush_loop(self) -> None:
        while True:
            time.sleep(FLUSH_INTERVAL_S)
            with self._lock:
                if self.f is None:
                    return
                if self._dirty:
                    self.f.flush()
                    self._dirty = False

    def flush(self) -> None:
        with self._lock:
            if self.f is not None:
                self.f.flush()
                self._dirty = False

    def close(self) -> None:
        with self._lock:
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
