"""A small model server built on the standard library, for chapter 14.6.

percentile         linear-interpolation percentile (NumPy's default method)
latency_summary    p50 / p95 / p99 / mean / max of a list of latencies
fanout_slow_prob   chance that at least one of n parallel calls is slow
ModelServer        JSON-over-HTTP server: GET /health, GET /metadata, POST /predict
DynamicBatcher     groups concurrent requests into batches (max size, max wait)
simulate_batching  deterministic single-worker simulation of a dynamic batcher
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Sequence

import numpy as np


def percentile(values: Sequence[float], q: float) -> float:
    """q-th percentile (0..100) with linear interpolation between order statistics.

    Position h = (n - 1) q / 100 in the sorted list; interpolate between the
    neighbours floor(h) and ceil(h). Same as numpy.percentile's default.
    """
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile of an empty list")
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    h = (len(xs) - 1) * q / 100
    lo, hi = math.floor(h), math.ceil(h)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def latency_summary(latencies: Sequence[float]) -> dict[str, float]:
    """The numbers a latency dashboard shows."""
    return {"n": len(latencies), "mean": sum(latencies) / len(latencies),
            "p50": percentile(latencies, 50), "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99), "max": max(latencies)}


def fanout_slow_prob(p_slow: float, n: int) -> float:
    """P(at least one of n independent calls is slow) when each is slow with p_slow."""
    return 1 - (1 - p_slow) ** n


class ModelServer:
    """Serve `predict_fn(X: ndarray) -> ndarray` as JSON over HTTP in a background thread.

    POST /predict with {"instances": [[x1, ..., xd], ...]} returns
    {"predictions": [...], "model_version": ...}. Invalid input gives HTTP 400.
    """

    def __init__(self, predict_fn: Callable[[np.ndarray], np.ndarray], n_features: int,
                 metadata: dict, host: str = "127.0.0.1", port: int = 0,
                 max_instances: int = 1000):
        self.predict_fn = predict_fn
        self.n_features = n_features
        self.metadata = metadata
        self.max_instances = max_instances
        self.latencies: list[float] = []      # seconds spent inside /predict
        self.counts = {"ok": 0, "bad_request": 0, "error": 0}
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), self._handler_class())
        self.httpd.daemon_threads = True
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "ModelServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def validate(self, body: object) -> np.ndarray:
        """Turn a request body into an (n, d) float array, or raise ValueError with a reason."""
        if not isinstance(body, dict) or "instances" not in body:
            raise ValueError('body must be a JSON object with key "instances"')
        rows = body["instances"]
        if not isinstance(rows, list) or not rows:
            raise ValueError('"instances" must be a non-empty list')
        if len(rows) > self.max_instances:
            raise ValueError(f"at most {self.max_instances} instances per request")
        for i, r in enumerate(rows):
            if not isinstance(r, list) or len(r) != self.n_features:
                raise ValueError(f"instance {i} must be a list of {self.n_features} numbers")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r):
                raise ValueError(f"instance {i} contains a non-number")
        X = np.asarray(rows, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("NaN or infinite values are not allowed")
        return X

    def _handler_class(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):          # keep the console quiet
                pass

            def _send(self, code: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, {"status": "ok"})
                elif self.path == "/metadata":
                    self._send(200, server.metadata)
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                if self.path != "/predict":
                    self._send(404, {"error": "not found"})
                    return
                t0 = time.perf_counter()
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    X = server.validate(json.loads(self.rfile.read(length)))
                except (ValueError, json.JSONDecodeError) as e:
                    with server._lock:
                        server.counts["bad_request"] += 1
                    self._send(400, {"error": str(e)})
                    return
                try:
                    preds = server.predict_fn(X)
                except Exception as e:                 # a bug in the model, not the client
                    with server._lock:
                        server.counts["error"] += 1
                    self._send(500, {"error": type(e).__name__})
                    return
                with server._lock:
                    server.counts["ok"] += 1
                    server.latencies.append(time.perf_counter() - t0)
                self._send(200, {"predictions": np.asarray(preds).tolist(),
                                 "model_version": server.metadata.get("version")})

        return Handler


class DynamicBatcher:
    """Collect single requests into batches for `predict_fn`.

    A batch is sent when it has `max_batch_size` items or when the oldest item in it
    has waited `max_wait_s` seconds, whichever comes first.
    """

    def __init__(self, predict_fn: Callable[[np.ndarray], np.ndarray], max_batch_size: int = 32,
                 max_wait_s: float = 0.005):
        self.predict_fn = predict_fn
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_s
        self.batch_sizes: list[int] = []
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def submit(self, x: Sequence[float]) -> Future:
        """Queue one instance; the Future resolves to its prediction."""
        fut: Future = Future()
        self._q.put((np.asarray(x, dtype=float), fut))
        return fut

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            batch = [first]
            deadline = time.perf_counter() + self.max_wait_s
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=remaining))
                except queue.Empty:
                    break
            X = np.stack([x for x, _ in batch])
            try:
                preds = self.predict_fn(X)
                for (_, fut), p in zip(batch, preds):
                    fut.set_result(p)
            except Exception as e:
                for _, fut in batch:
                    fut.set_exception(e)
            self.batch_sizes.append(len(batch))

    def close(self) -> None:
        self._stop.set()
        self._worker.join()


def simulate_batching(arrivals: Sequence[float], max_batch: int, max_wait: float,
                      setup: float, per_item: float) -> tuple[np.ndarray, list[int]]:
    """Simulate one worker with dynamic batching; return (latency per request, batch sizes).

    A batch of n items takes setup + per_item * n seconds. The worker starts a batch
    at the later of (a) the moment it is free and (b) the moment the batch is full or
    the oldest waiting request has waited max_wait. It then takes every request that
    has arrived by then, up to max_batch.
    """
    a = np.asarray(arrivals, dtype=float)
    if np.any(np.diff(a) < 0):
        raise ValueError("arrivals must be sorted")
    n = len(a)
    latency = np.empty(n)
    sizes: list[int] = []
    free_at, i = 0.0, 0
    while i < n:
        full_at = a[i + max_batch - 1] if i + max_batch - 1 < n else math.inf
        start = max(free_at, min(a[i] + max_wait, full_at))
        j = i
        while j < n and j - i < max_batch and a[j] <= start:
            j += 1
        done = start + setup + per_item * (j - i)
        latency[i:j] = done - a[i:j]
        sizes.append(j - i)
        free_at, i = done, j
    return latency, sizes
