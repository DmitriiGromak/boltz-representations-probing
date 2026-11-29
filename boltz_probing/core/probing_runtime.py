from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import contextmanager

from joblib import Parallel, delayed


class Timers:
    def __init__(self):
        self._lock = threading.Lock()
        self._sec = defaultdict(float)
        self._n = defaultdict(int)

    def add(self, key: str, seconds: float, n: int = 1) -> None:
        with self._lock:
            self._sec[key] += seconds
            self._n[key] += n

    @contextmanager
    def timed(self, key: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(key, time.perf_counter() - t0)

    def snapshot(self) -> dict:
        with self._lock:
            return {k: (self._sec[k], self._n[k]) for k in self._sec}

    @staticmethod
    def diff(before: dict, after: dict) -> dict:
        out = {}
        for k, (s, n) in after.items():
            s0, n0 = before.get(k, (0.0, 0))
            if s - s0 > 0 or n - n0 > 0:
                out[k] = (s - s0, n - n0)
        return out


TIMERS = Timers()


def format_timing(prefix: str, delta: dict) -> str:
    """One log line: task seconds per analysis and per phase."""
    by_an = {
        k.split("[", 1)[1][:-1]: v[0]
        for k, v in delta.items()
        if k.startswith(f"{prefix}.task[")
    }
    phases = {
        k.split(".", 1)[1]: v[0]
        for k, v in delta.items()
        if k.startswith(f"{prefix}.") and "[" not in k
    }
    total = sum(by_an.values()) or 1.0
    a = ", ".join(
        f"{k}={v:.0f}s ({100 * v / total:.0f}%)"
        for k, v in sorted(by_an.items(), key=lambda kv: -kv[1])
    )
    p = ", ".join(
        f"{k}={v:.0f}s" for k, v in sorted(phases.items(), key=lambda kv: -kv[1])
    )
    sp = delta.get("spearman", (0.0, 0))[0]
    return (
        f"[{prefix}] task-seconds by analysis: {a} | by phase: {p} | spearman={sp:.1f}s"
    )


def run_tasks_lpt(items: list, fn, cost, n_jobs: int) -> list:
    """items: list of argument tuples for fn; cost(item) -> float. Returns [fn(*item)] in input order."""
    order = sorted(range(len(items)), key=lambda i: -cost(items[i]))
    res = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(fn)(*items[i]) for i in order
    )
    out = [None] * len(items)
    for pos, i in enumerate(order):
        out[i] = res[pos]
    return out
