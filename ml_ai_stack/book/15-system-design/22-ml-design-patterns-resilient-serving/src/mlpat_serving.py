"""Serving functions with named signatures, and a local HTTP endpoint for timing (chapter 15.22)."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class UnknownSignature(KeyError):
    """Raised when a caller asks for a signature the model does not export."""


def make_ticket_data(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic 'will this support ticket escalate?' data: 5 features, a linear score plus noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    w = np.array([1.5, -1.0, 0.8, 0.0, 0.5])
    return x, (x @ w + rng.normal(0, 1, n) > 0).astype(int)


class ServedModel:
    """A trained model exported with named signatures.

    `default`: probability and class name (postprocessing the training graph never needed: sigmoid, clip, name lookup).
    `logits`:  raw scores, for callers that calibrate or combine them themselves.
    `explain`: per-feature attribution by sampled Shapley values against a background sample;
               deliberately expensive (hundreds of model calls per request), so only callers who ask for it pay for it.
    """

    CLASS_NAMES = ("keep", "escalate")

    def __init__(self, x_train: np.ndarray, y_train: np.ndarray, n_background: int = 400):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(x_train, y_train)
        self.background = x_train[:n_background]
        self.signatures: dict[str, Callable[[np.ndarray], dict]] = {
            "default": self._default, "logits": self._logits, "explain": self._explain}

    def _logits(self, x: np.ndarray) -> dict:
        return {"logits": self.pipe.decision_function(x)}

    def _default(self, x: np.ndarray) -> dict:
        z = self.pipe.decision_function(x)
        p = np.clip(1 / (1 + np.exp(-z)), 1e-4, 1 - 1e-4)          # serving-only postprocessing
        return {"probability": p, "class": [self.CLASS_NAMES[int(v)] for v in (p >= 0.5)]}

    def _explain(self, x: np.ndarray, n_perm: int = 30, seed: int = 0) -> dict:
        """Sampled Shapley values: for each of `n_perm` background rows (drawn without replacement), switch the features
        from the background row's values to the request's values in a random order, and credit each change in
        probability to the feature that was switched. One model call per step.

        Every walk starts at the background row's probability and ends at the request's, so the attributions add up
        exactly to p(request) - baseline, where `baseline` is the mean probability of the sampled background rows.
        """
        rng = np.random.default_rng(seed)
        out = np.zeros(x.shape, dtype=float)
        baseline = np.zeros(len(x))
        for i, row in enumerate(x):
            for b in rng.choice(len(self.background), n_perm, replace=False):
                z = self.background[b].copy()
                prev = self.pipe.predict_proba(z[None])[0, 1]
                baseline[i] += prev / n_perm
                for j in rng.permutation(x.shape[1]):
                    z[j] = row[j]
                    cur = self.pipe.predict_proba(z[None])[0, 1]
                    out[i, j] += (cur - prev) / n_perm
                    prev = cur
        return {"attribution": out, "baseline": baseline}

    def serve(self, signature: str, x: np.ndarray) -> dict:
        if signature not in self.signatures:
            raise UnknownSignature(f"unknown signature {signature!r}; available: {sorted(self.signatures)}")
        return self.signatures[signature](np.atleast_2d(x))


class LocalEndpoint:
    """The same model behind a local HTTP endpoint (standard library only). POST {"signature": ..., "x": [[...]]}."""

    def __init__(self, served: ServedModel):
        outer = served

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                res = outer.serve(body.get("signature", "default"), np.array(body["x"]))
                payload = json.dumps({k: np.asarray(v).tolist() for k, v in res.items()}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def start(self) -> "LocalEndpoint":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, signature: str, x: np.ndarray) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps({"signature": signature, "x": np.atleast_2d(x).tolist()}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
