"""Solutions to the exercises of chapter 14.16 ML platforms and cloud ML."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_platform import fair_share  # noqa: E402


def months_to_breakeven(start_hours: float, monthly_growth: float, breakeven_hours: float) -> int:
    """Exercise 1: first month index m (from 0) with start * (1 + g)^m >= break-even."""
    if start_hours >= breakeven_hours:
        return 0
    if monthly_growth <= 0:
        raise ValueError("usage never reaches the break-even")
    return math.ceil(math.log(breakeven_hours / start_hours) / math.log(1 + monthly_growth))


def guaranteed_then_fair(capacity: float, demands: dict[str, float],
                         guarantees: dict[str, float]) -> dict[str, float]:
    """Exercise 2: each team first gets min(demand, guarantee); what is left is shared by
    max-min fairness over the remaining demand."""
    first = {t: min(d, guarantees.get(t, 0.0)) for t, d in demands.items()}
    left = capacity - sum(first.values())
    if left < 0:
        raise ValueError("guarantees exceed capacity")
    rest = fair_share(left, {t: demands[t] - first[t] for t in demands})
    return {t: first[t] + rest[t] for t in demands}


def spot_wall_hours(job_hours: float, interruptions_per_hour: float, checkpoint_every_h: float,
                    restart_overhead_h: float, checkpoint_cost_h: float) -> float:
    """Exercise 3: wall time when each checkpoint also costs `checkpoint_cost_h` hours."""
    work = job_hours * (1 + checkpoint_cost_h / checkpoint_every_h)
    waste = interruptions_per_hour * (checkpoint_every_h / 2 + restart_overhead_h)
    return math.inf if waste >= 1 else work / (1 - waste)


def best_checkpoint_interval(job_hours: float, interruptions_per_hour: float,
                             restart_overhead_h: float, checkpoint_cost_h: float) -> dict:
    """Exercise 3: grid search for the interval with the least wall time, next to Young's
    approximation sqrt(2 * checkpoint_cost / rate)."""
    grid = [i / 100 for i in range(1, 801)]
    best = min(grid, key=lambda k: spot_wall_hours(job_hours, interruptions_per_hour, k,
                                                  restart_overhead_h, checkpoint_cost_h))
    return {"best_h": best,
            "wall_h": spot_wall_hours(job_hours, interruptions_per_hour, best, restart_overhead_h,
                                      checkpoint_cost_h),
            "young_h": math.sqrt(2 * checkpoint_cost_h / interruptions_per_hour)}


def showback(gpu_hours: dict[str, float], idle_hours: float, price: float,
             quotas: dict[str, float]) -> dict[str, float]:
    """Exercise 4: each team pays for what it used plus a share of idle capacity in proportion
    to its quota (guaranteed capacity has to be paid for even when unused)."""
    total_quota = sum(quotas.values())
    return {t: price * (gpu_hours.get(t, 0.0) + idle_hours * quotas[t] / total_quota) for t in quotas}


def mig_savings(services: dict[str, int], slices: dict[str, int], gpu_hour_usd: float, hours: float = 730) -> dict:
    """Monthly GPU cost of serving `services` with one whole GPU per replica versus MIG slices,
    and the saving. 730 hours is an average month."""
    from ml_platform import gpus_mig, gpus_whole
    whole = gpus_whole(services) * gpu_hour_usd * hours
    mig = gpus_mig(services, slices)[0] * gpu_hour_usd * hours
    return {"whole_usd": whole, "mig_usd": mig, "saving_usd": whole - mig}
