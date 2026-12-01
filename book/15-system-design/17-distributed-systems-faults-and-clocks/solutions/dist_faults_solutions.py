"""Solutions for chapter 15.17 exercises."""
from __future__ import annotations

import random

from clocks_sim import ntp_estimate, ntp_exchange
from dist_faults import call_outcomes, lease_scenario


def executed_share(timeout: float, n: int = 20000, seed: int = 0) -> float:
    """Exercise 1: among the calls that time out, the share where the remote had executed the request."""
    r = call_outcomes(n, seed, timeout=timeout)
    return r["executed_on_timeout"] / r["timeouts"] if r["timeouts"] else 0.0


def resync_interval(ppm_a: float, ppm_b: float, max_error: float) -> float:
    """Exercise 2: longest time between synchronisations so that two clocks drifting in opposite directions
    (rates ppm_a and ppm_b, in parts per million, of opposite sign or not) never differ by more than max_error."""
    rate = abs(ppm_a - ppm_b) * 1e-6
    return max_error / rate


def corruption_threshold(lease: float = 10.0, check_at: float = 1.0, step: float = 0.25, limit: float = 60.0) -> float:
    """Exercise 3: the smallest pause (searched in `step` seconds) at which the client's stale write corrupts
    the data when there is no fencing. Returns inf if none up to `limit`."""
    p = 0.0
    while p <= limit:
        if lease_scenario(p, lease=lease, fencing=False)["corrupted"]:
            return p
        p += step
    return float("inf")


def ntp_worst_error(trials: int = 5000, seed: int = 0) -> tuple[float, bool]:
    """Exercise 4: random asymmetric paths. Return (largest error seen, whether error <= delay / 2 in every trial)."""
    rng = random.Random(seed)
    worst, ok = 0.0, True
    for _ in range(trials):
        true_offset = rng.uniform(-1, 1)
        d_out, d_back = rng.uniform(0.001, 0.2), rng.uniform(0.001, 0.2)
        off, delay = ntp_estimate(*ntp_exchange(true_offset, d_out, d_back))
        err = abs(off + true_offset)
        worst = max(worst, err)
        ok &= err <= delay / 2 + 1e-9
    return worst, ok


class LamportNode:
    """Exercise 5: a node with a Lamport counter that stamps writes and merges counters on receipt."""

    def __init__(self, name: str):
        self.name, self.counter = name, 0

    def stamp(self) -> tuple[int, str]:
        self.counter += 1
        return (self.counter, self.name)

    def observe(self, stamp: tuple[int, str]) -> None:
        self.counter = max(self.counter, stamp[0])


def lamport_lww_final(chain_length: int, n_nodes: int, seed: int) -> tuple[str, str]:
    """A client performs `chain_length` causally ordered writes, each on a random node, carrying the stamp it
    last saw to the next node. Return (value kept by last-write-wins on Lamport stamps, the causally last value)."""
    rng = random.Random(seed)
    nodes = [LamportNode(f"n{i}") for i in range(n_nodes)]
    best: tuple[tuple[int, str], str] | None = None
    seen = (0, "")
    for i in range(chain_length):
        node = rng.choice(nodes)
        node.observe(seen)
        s = node.stamp()
        seen = s
        if best is None or s > best[0]:
            best = (s, f"v{i}")
    return best[1], f"v{chain_length - 1}"
