"""Reference solutions for the chapter 15.11 exercises.

Exercise 5 (written part). Bottlenecks of the photo service, in the order the
numbers expose them: (1) egress bandwidth dominates, so a CDN is not optional;
its hit rate, not the origin's speed, sets the origin load. (2) Storage grows
without bound, so tiering old photos to cheaper storage is the main cost lever.
(3) Uploads are small in rate, so one partitioned, replicated metadata store is
fine; the hard part is not losing an acknowledged upload, hence synchronous
replication of the object before the 200 response (a latency versus durability
trade-off).
"""
from __future__ import annotations

import numpy as np

from sysmethod_calc import Q, littles_law, round_sig


def serving_estimate(users_per_day: float, requests_per_user: float, peak_factor: float,
                     response_bytes: float) -> dict[str, float]:
    """Average and peak requests per second, and peak egress in Gbit/s."""
    avg = Q(users_per_day * requests_per_user, "req") / Q(1, "day")
    peak = avg * peak_factor
    egress = peak * Q(response_bytes, "B/req")
    return {"avg_rps": avg.to("req/s"), "peak_rps": peak.to("req/s"), "peak_gbit_s": egress.to("Gbit/s")}


def connections_needed(rps: float, mean_latency_ms: float) -> float:
    """Little's law: average requests in flight = rate x time in system."""
    return littles_law(Q(rps, "req/s"), Q(mean_latency_ms, "ms")).to("req")


def max_utilization_for_p99(service_rate: float, p99_target_s: float) -> float:
    """Largest utilisation rho = lambda / mu of an M/M/1 queue whose p99
    response time stays within `p99_target_s`.

    p99 = ln(100) / (mu - lambda) <= T  =>  lambda <= mu - ln(100) / T."""
    lam = service_rate - np.log(100.0) / p99_target_s
    if lam <= 0:
        raise ValueError("target is below the service time: no load is acceptable")
    return float(lam / service_rate)


def cache_size_for_hit_rate(n_items: int, target: float, exponent: float = 1.0) -> int:
    """Smallest number of most-popular items whose Zipf share reaches `target`."""
    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")
    w = 1.0 / np.arange(1, n_items + 1) ** exponent
    share = np.cumsum(w) / w.sum()
    return int(np.searchsorted(share, target - 1e-12) + 1)


def photo_service_estimate(daily_uploads: float, photo_mb: float, thumb_ratio: float,
                           replication: int, views_per_upload_per_day: float,
                           view_kb: float, peak_factor: float, cdn_hit_rate: float) -> dict[str, float]:
    """Numbers for a photo-sharing service (all inputs are assumptions).

    thumb_ratio: bytes of thumbnails per byte of original.
    Returns uploads/s at peak, new storage per year in PB (replicated, with
    thumbnails), peak egress in Gbit/s and the share of it that reaches the origin."""
    up_peak = Q(daily_uploads, "req") / Q(1, "day") * peak_factor
    per_year = Q(daily_uploads * 365 * photo_mb * (1 + thumb_ratio) * replication, "MB")
    views_per_s = Q(daily_uploads * views_per_upload_per_day, "req") / Q(1, "day") * peak_factor
    egress = views_per_s * Q(view_kb, "KB/req")
    origin = egress * (1.0 - cdn_hit_rate)
    return {"uploads_per_s_peak": round_sig(up_peak.to("req/s"), 2),
            "new_storage_PB_per_year": round_sig(per_year.to("PB"), 2),
            "egress_gbit_s_peak": round_sig(egress.to("Gbit/s"), 2),
            "origin_gbit_s_peak": round_sig(origin.to("Gbit/s"), 2)}
