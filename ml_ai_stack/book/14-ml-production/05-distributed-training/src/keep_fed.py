"""Keeping the accelerator fed: loading, prefetching, caching (chapter 14.5, Step 11).

A dataset whose items take a fixed time to "decode" (time.sleep, standing in for image decoding and augmentation),
a loop whose "accelerator step" also takes a fixed time, and loaders that load in the background with threads.
Threads are enough here because sleeping releases the interpreter lock; real decoding in Python would need worker
processes (torch.utils.data.DataLoader(num_workers=...)), which is the same idea with a heavier setup.
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np


class SlowDataset:
    """Item i is a vector derived from i; reading it costs `decode_s` seconds, unless it is cached."""

    def __init__(self, n: int = 256, decode_s: float = 0.002, cache: bool = False, dim: int = 8):
        self.n, self.decode_s, self.dim = n, decode_s, dim
        self._cache: dict[int, np.ndarray] | None = {} if cache else None
        self.decodes = 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> np.ndarray:
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        time.sleep(self.decode_s)
        self.decodes += 1
        item = np.full(self.dim, float(i))
        if self._cache is not None:
            self._cache[i] = item
        return item


def _batch(ds, idx):
    return np.stack([ds[i] for i in idx])


def _batches(n: int, batch: int, epochs: int):
    for _ in range(epochs):
        for s in range(0, n - batch + 1, batch):
            yield list(range(s, s + batch))


def run_epochs(ds, batch: int, step_s: float, epochs: int = 1, workers: int = 0, prefetch: int = 2):
    """Train-loop skeleton. With workers = 0 the loop loads each batch itself, then runs the accelerator step. With
    workers >= 1 that many threads fill a queue of at most `prefetch` batches while the accelerator step runs.

    Returns dict(seconds, batches, wait_fraction, throughput) where wait_fraction is the share of wall-clock time the
    loop spent waiting for data, and throughput is items per second."""
    index_lists = list(_batches(len(ds), batch, epochs))
    waited = 0.0
    start = time.perf_counter()
    if workers == 0:
        for idx in index_lists:
            t0 = time.perf_counter()
            _batch(ds, idx)
            waited += time.perf_counter() - t0
            time.sleep(step_s)                                     # the accelerator is busy
    else:
        q: queue.Queue = queue.Queue(maxsize=prefetch)
        work: queue.Queue = queue.Queue()
        for k, idx in enumerate(index_lists):
            work.put((k, idx))
        done = {}
        lock = threading.Lock()

        def worker():
            while True:
                try:
                    k, idx = work.get_nowait()
                except queue.Empty:
                    return
                b = _batch(ds, idx)
                while True:                                        # keep order: only enqueue batch k when it is next
                    with lock:
                        if k == len(done):
                            done[k] = True
                            q.put(b)
                            break
                    time.sleep(0.0005)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
        for t in threads:
            t.start()
        for _ in index_lists:
            t0 = time.perf_counter()
            q.get()
            waited += time.perf_counter() - t0
            time.sleep(step_s)
        for t in threads:
            t.join()
    total = time.perf_counter() - start
    return {"seconds": total, "batches": len(index_lists), "wait_fraction": waited / total,
            "throughput": len(index_lists) * batch / total}
