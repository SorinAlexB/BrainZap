"""Clocks, chapter 15.17: drift arithmetic, the NTP offset estimate, last-write-wins
under clock skew (and a Lamport-clock repair), and a TrueTime-style interval clock with commit wait."""
from __future__ import annotations

import random

SECONDS_PER_DAY = 86_400


def drift_seconds(ppm: float, seconds: float) -> float:
    """A clock that runs `ppm` parts per million fast gains this many seconds in `seconds`."""
    return ppm * 1e-6 * seconds


def max_divergence(drift_a_ppm: float, drift_b_ppm: float, resync_every: float, horizon: float, step: float = 0.5,
                   seed: int = 0) -> float:
    """Two clocks drift at constant (opposite) rates and are both set to true time every
    `resync_every` seconds. Largest |difference| between them over `horizon` seconds."""
    worst, t = 0.0, 0.0
    last_sync = 0.0
    while t <= horizon:
        if t - last_sync >= resync_every:
            last_sync = t
        since = t - last_sync
        a = since * (1 + drift_a_ppm * 1e-6)
        b = since * (1 + drift_b_ppm * 1e-6)
        worst = max(worst, abs(a - b))
        t += step
    return worst


def ntp_estimate(t1: float, t2: float, t3: float, t4: float) -> tuple[float, float]:
    """Offset and round-trip delay from four timestamps: the client sent at t1 (client clock), the server
    received at t2 and replied at t3 (server clock), the client received at t4 (client clock).
        offset = ((t2 - t1) + (t3 - t4)) / 2    (how far the server clock is ahead of the client's)
        delay  = (t4 - t1) - (t3 - t2)          (time on the network, excluding the server's processing)"""
    return ((t2 - t1) + (t3 - t4)) / 2, (t4 - t1) - (t3 - t2)


def ntp_exchange(client_offset: float, d_out: float, d_back: float, processing: float = 0.001,
                 t_start: float = 100.0) -> tuple[float, float, float, float]:
    """The four timestamps of one exchange. The client's clock reads true time + client_offset;
    the server's clock is exact. Messages take d_out and d_back seconds."""
    t1 = t_start + client_offset
    t2 = t_start + d_out
    t3 = t2 + processing
    t4 = t_start + d_out + processing + d_back + client_offset
    return t1, t2, t3, t4


# ------------------------------------------------- last write wins under skew

def lww_trial(skew: float, gap: float, use_lamport: bool) -> bool:
    """A client writes `x = 1` on node A, then, `gap` seconds later (a causally later write: it has seen
    the first), writes `x = 2` on node B whose clock is `skew` seconds behind. True if the later write survives.
    Last write wins keeps the larger timestamp; the Lamport variant stamps with (counter, node) where the
    counter is one more than the largest counter the client has seen."""
    if use_lamport:
        stamp_a = (1, "A")
        stamp_b = (stamp_a[0] + 1, "B")             # the client carries A's counter to B
        return stamp_b > stamp_a
    t_a = 1000.0                                       # A's clock (true time)
    t_b = 1000.0 + gap - skew                          # B's clock reads true time minus its skew
    return t_b > t_a


def lww_loss_rate(skew: float, mean_gap: float, trials: int, seed: int, use_lamport: bool = False) -> float:
    rng = random.Random(seed)
    lost = sum(not lww_trial(skew, rng.expovariate(1 / mean_gap), use_lamport) for _ in range(trials))
    return lost / trials


# --------------------------------------------- interval clocks and commit wait

def commit_order_errors(epsilon: float, trials: int, seed: int, commit_wait: bool) -> dict[str, float]:
    """Each node's clock has an error e in [-epsilon, epsilon] and reports its time as the interval
    [reading - epsilon, reading + epsilon], which always contains true time. Transaction 1 on node 1 picks
    commit timestamp s1 = latest bound of its reading. Without commit wait, transaction 2 on node 2 starts
    a random time up to `epsilon` after T1 committed (true time). With commit wait, T1 first waits until its
    earliest bound exceeds s1 (that takes 2 * epsilon), and T2 starts after that. T2 picks s2 the same way.
    Returns the share of trials where s2 <= s1 (T2 is ordered before T1 although it started after T1
    committed) and the mean commit wait."""
    rng = random.Random(seed)
    wrong = 0
    waits = 0.0
    for _ in range(trials):
        e1, e2 = rng.uniform(-epsilon, epsilon), rng.uniform(-epsilon, epsilon)
        t_commit = 0.0                                    # true time at which T1 chooses its timestamp
        s1 = t_commit + e1 + epsilon                      # reading is true + e1; latest bound adds epsilon
        if commit_wait:
            wait = s1 + epsilon - e1 - t_commit           # true time until reading - epsilon > s1
            wait += 1e-9
            waits += wait
        else:
            wait = 0.0
        t2 = t_commit + wait + rng.uniform(1e-6, epsilon)
        s2 = t2 + e2 + epsilon
        wrong += s2 <= s1
    return {"misordered": wrong / trials, "mean_wait": waits / trials}
