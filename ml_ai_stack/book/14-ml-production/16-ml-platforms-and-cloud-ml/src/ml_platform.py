"""ML platform economics and scheduling: a build-vs-buy cost model, weighted fair sharing
of a GPU pool between teams, quota-based admission with borrowing and preemption, and the
expected cost of training on interruptible (spot) capacity."""
from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------- build vs buy
@dataclass
class Option:
    """Monthly cost model of one way to run the platform."""
    name: str
    setup: float              # one-off cost: migration, integration, initial build
    people: float             # engineers needed to run it (full-time equivalents)
    fixed_monthly: float      # licences, control-plane fees, always-on infrastructure
    per_gpu_hour: float       # what one GPU hour of training or serving costs on this option


def monthly_cost(opt: Option, gpu_hours: float, cost_per_engineer_month: float) -> float:
    return opt.fixed_monthly + opt.people * cost_per_engineer_month + opt.per_gpu_hour * gpu_hours


def tco(opt: Option, gpu_hours_by_month: list[float], cost_per_engineer_month: float) -> float:
    """Total cost of ownership over the months given (setup plus every month)."""
    return opt.setup + sum(monthly_cost(opt, h, cost_per_engineer_month) for h in gpu_hours_by_month)


def breakeven_gpu_hours(a: Option, b: Option, cost_per_engineer_month: float) -> float | None:
    """Monthly GPU hours above which `a` is cheaper per month than `b` (ignoring setup).
    None if the line never crosses (one option is always cheaper per hour)."""
    fixed_a = a.fixed_monthly + a.people * cost_per_engineer_month
    fixed_b = b.fixed_monthly + b.people * cost_per_engineer_month
    if a.per_gpu_hour == b.per_gpu_hour:
        return None
    h = (fixed_a - fixed_b) / (b.per_gpu_hour - a.per_gpu_hour)
    return h if h >= 0 else None


# ---------------------------------------------------------------- fair sharing
def fair_share(capacity: float, demands: dict[str, float],
               weights: dict[str, float] | None = None) -> dict[str, float]:
    """Weighted max-min fairness (water-filling): no team gets more than it asks for, and
    capacity a team does not need is shared among the others in proportion to weight."""
    weights = weights or {t: 1.0 for t in demands}
    alloc = {t: 0.0 for t in demands}
    active = {t for t, d in demands.items() if d > 0}
    left = float(capacity)
    while active and left > 1e-9:
        total_w = sum(weights[t] for t in active)
        share = {t: left * weights[t] / total_w for t in active}
        satisfied = {t for t in active if demands[t] - alloc[t] <= share[t] + 1e-9}
        if not satisfied:                       # nobody can be filled: split what is left and stop
            for t in active:
                alloc[t] += share[t]
            break
        for t in satisfied:
            left -= demands[t] - alloc[t]
            alloc[t] = demands[t]
        active -= satisfied
    return alloc


# ---------------------------------------------------------------- quotas with borrowing
@dataclass
class Job:
    name: str
    team: str
    gpus: int


def admit(jobs: list[Job], quotas: dict[str, int], capacity: int) -> dict:
    """Admit jobs in order. A job inside its team's guaranteed quota always runs, preempting
    borrowed jobs of other teams if the pool is full. A job beyond quota may borrow idle GPUs
    but is marked preemptible."""
    running: list[tuple[Job, bool]] = []         # (job, borrowed?)
    queued, preempted = [], []

    def used(team: str | None = None, borrowed: bool | None = None) -> int:
        return sum(j.gpus for j, b in running
                   if (team is None or j.team == team) and (borrowed is None or b == borrowed))

    for job in jobs:
        in_quota = used(job.team, borrowed=False) + job.gpus <= quotas.get(job.team, 0)
        free = capacity - used()
        if in_quota:
            while free < job.gpus:                # reclaim borrowed GPUs, newest first
                victim = next(((j, b) for j, b in reversed(running) if b and j.team != job.team), None)
                if victim is None:
                    break
                running.remove(victim)
                preempted.append(victim[0].name)
                free = capacity - used()
            if free >= job.gpus:
                running.append((job, False))
            else:
                queued.append(job.name)
        elif free >= job.gpus:
            running.append((job, True))
        else:
            queued.append(job.name)
    return {"running": [(j.name, "borrowed" if b else "guaranteed") for j, b in running],
            "queued": queued, "preempted": preempted, "used": used()}


# ---------------------------------------------------------------- spot capacity
def spot_expected_cost(job_hours: float, on_demand_rate: float, spot_discount: float,
                       interruptions_per_hour: float, checkpoint_every_h: float,
                       restart_overhead_h: float) -> dict:
    """Expected cost of a job on spot GPUs that are reclaimed at a Poisson rate. Each
    interruption loses on average half a checkpoint interval plus the restart time."""
    spot_rate = on_demand_rate * (1 - spot_discount)
    lost_per_interruption = checkpoint_every_h / 2 + restart_overhead_h
    # Wall hours W solve W = job_hours + interruptions_per_hour * W * lost_per_interruption.
    waste = interruptions_per_hour * lost_per_interruption
    if waste >= 1:
        return {"wall_hours": float("inf"), "spot_cost": float("inf"),
                "on_demand_cost": job_hours * on_demand_rate, "saving": float("-inf")}
    wall = job_hours / (1 - waste)
    spot_cost = wall * spot_rate
    od_cost = job_hours * on_demand_rate
    return {"wall_hours": wall, "spot_cost": spot_cost, "on_demand_cost": od_cost,
            "saving": 1 - spot_cost / od_cost}
