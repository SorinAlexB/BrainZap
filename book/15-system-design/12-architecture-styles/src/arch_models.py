"""Back-of-the-envelope models for comparing architecture styles.

Three questions, each answerable with a few lines of arithmetic or simulation:
how does splitting one process into k services change availability and tail
latency, how often does a serverless function start cold, and when is
pay-per-use cheaper than an always-on server. All prices and latencies passed in
are illustrative parameters, not any provider's real numbers.
"""
from __future__ import annotations

import math

import numpy as np


def chain_availability(a: float, k: int) -> float:
    """A request needs k independent services in series, each available with probability a."""
    return a ** k


def per_service_target(target: float, k: int) -> float:
    """The availability each of k serial services needs for the chain to reach `target`."""
    return target ** (1 / k)


def with_retries(a: float, attempts: int) -> float:
    """Probability that at least one of `attempts` independent tries succeeds (idempotent calls, independent failures)."""
    return 1 - (1 - a) ** attempts


def chain_latency(k: int, median_ms: float = 20.0, sigma: float = 0.6, n: int = 200_000, seed: int = 0) -> dict[str, float]:
    """Latency of k sequential calls, each lognormal with the given median and shape sigma.

    Returns the p50 and p99 of the total, and the sum of the single-call p99s for comparison.
    """
    rng = np.random.default_rng(seed)
    calls = rng.lognormal(mean=math.log(median_ms), sigma=sigma, size=(n, k))
    total = calls.sum(axis=1)
    return {"p50": float(np.percentile(total, 50)), "p99": float(np.percentile(total, 99)),
            "sum_of_single_p99": float(k * np.percentile(calls[:, 0], 99))}


def cold_start_fraction(rate_per_s: float, keep_warm_s: float) -> float:
    """Share of requests that find a single function instance cold.

    Poisson arrivals at `rate_per_s`; the instance stays warm for `keep_warm_s` after each request
    (one instance, one request at a time). A request is cold when the gap since the previous one exceeds
    keep_warm: probability exp(-rate * keep_warm). The first request overall is ignored.
    """
    return math.exp(-rate_per_s * keep_warm_s)


def simulate_cold_fraction(rate_per_s: float, keep_warm_s: float, n: int = 200_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1 / rate_per_s, size=n)
    return float(np.mean(gaps > keep_warm_s))


HOURS_PER_MONTH = 730.0


def always_on_cost(instances: int, price_per_hour: float) -> float:
    return instances * price_per_hour * HOURS_PER_MONTH


def instances_needed(requests_per_month: float, duration_s: float, concurrency: int = 4,
                     max_utilization: float = 0.6) -> int:
    """Always-on instances that carry the load: busy slots = rate x duration, each instance has `concurrency` slots."""
    rate = requests_per_month / (HOURS_PER_MONTH * 3600.0)
    return max(1, math.ceil(rate * duration_s / (concurrency * max_utilization)))


def serverless_cost(requests_per_month: float, duration_s: float, memory_gb: float,
                    price_per_gb_second: float, price_per_million_requests: float) -> float:
    """Pay per use: compute time (GB-seconds) plus a per-request fee."""
    return requests_per_month * duration_s * memory_gb * price_per_gb_second + requests_per_month / 1e6 * price_per_million_requests


def break_even_requests(instance_cost_month: float, duration_s: float, memory_gb: float,
                        price_per_gb_second: float, price_per_million_requests: float) -> float:
    """Monthly request count above which one always-on instance is cheaper than serverless.

    Only meaningful if that one instance can carry the volume (see `instances_needed`)."""
    per_request = duration_s * memory_gb * price_per_gb_second + price_per_million_requests / 1e6
    return instance_cost_month / per_request
