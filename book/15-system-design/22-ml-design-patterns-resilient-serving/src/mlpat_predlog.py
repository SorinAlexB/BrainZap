"""A fuller prediction log: schema, deterministic input sampling, cross-server aggregation, action-aware outcomes (chapter 15.22)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any, Sequence

import numpy as np

SCHEMA = """CREATE TABLE prediction_log (
    request_id TEXT, ts REAL, model TEXT, version TEXT, server TEXT,
    input_hash TEXT, input_json TEXT, output REAL, action TEXT, explanation TEXT)"""


def open_prediction_log() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.execute(SCHEMA)
    con.execute("CREATE TABLE outcomes (request_id TEXT PRIMARY KEY, outcome INTEGER)")
    return con


def input_hash(x: Sequence[float]) -> str:
    """Short digest of the request's features (rounded to 6 places): proves what was scored without storing it."""
    return hashlib.sha256(json.dumps([round(float(v), 6) for v in x]).encode()).hexdigest()[:16]


def keep_input(request_id: str, rate: float) -> bool:
    """Deterministic choice from a hash of the request id: every server and every rerun decides the same way,
    and the kept requests are a uniform random subset of all requests."""
    return int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) / 2 ** 32 < rate


class PredictionLogger:
    """One logger per server. Always logs the hash and the output; stores the input itself only for sampled requests."""

    def __init__(self, con: sqlite3.Connection, server: str, input_sample_rate: float = 0.05):
        self.con, self.server, self.rate = con, server, input_sample_rate

    def log(self, request_id: str, ts: float, model: str, version: str, x: Sequence[float], output: float,
            action: str, explanation: dict[str, float] | None = None) -> None:
        stored = json.dumps([round(float(v), 6) for v in x]) if keep_input(request_id, self.rate) else None
        self.con.execute("INSERT INTO prediction_log VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (request_id, ts, model, version, self.server, input_hash(x), stored, float(output), action,
                          json.dumps(explanation) if explanation else None))


def top_k_explanation(attribution: np.ndarray, names: Sequence[str], k: int = 2) -> dict[str, float]:
    """The k features with the largest absolute attribution, as {name: value}."""
    order = np.argsort(-np.abs(attribution))[:k]
    return {names[i]: round(float(attribution[i]), 4) for i in order}


def per_model_version(con: sqlite3.Connection) -> list[tuple[str, str, int, int, float]]:
    """(model, version, number of servers that served it, requests, mean output), pooled over all servers."""
    return con.execute("""SELECT model, version, COUNT(DISTINCT server), COUNT(*), AVG(output)
                          FROM prediction_log GROUP BY model, version ORDER BY model, version""").fetchall()


def per_server(con: sqlite3.Connection) -> list[tuple[str, str, int]]:
    return con.execute("SELECT server, version, COUNT(*) FROM prediction_log GROUP BY server, version ORDER BY server").fetchall()


def add_outcomes(con: sqlite3.Connection, outcomes: dict[str, int]) -> None:
    con.executemany("INSERT INTO outcomes VALUES (?, ?)", list(outcomes.items()))


def outcome_by_action(con: sqlite3.Connection, version: str | None = None) -> list[tuple[str, int, float, float]]:
    """(action, labelled requests, mean predicted output, observed outcome rate). Rows without an outcome are left out."""
    q = """SELECT p.action, COUNT(*), AVG(p.output), AVG(o.outcome) FROM prediction_log p
           JOIN outcomes o ON o.request_id = p.request_id {} GROUP BY p.action ORDER BY p.action"""
    if version is None:
        return con.execute(q.format("")).fetchall()
    return con.execute(q.format("WHERE p.version = ?"), (version,)).fetchall()


def sampled_inputs(con: sqlite3.Connection) -> np.ndarray:
    rows = [json.loads(r[0]) for r in con.execute("SELECT input_json FROM prediction_log WHERE input_json IS NOT NULL")]
    return np.array(rows, dtype=float)
