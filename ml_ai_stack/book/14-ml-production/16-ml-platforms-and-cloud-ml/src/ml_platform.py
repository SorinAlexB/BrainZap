"""ML platform economics and scheduling: a build-vs-buy cost model, weighted fair sharing
of a GPU pool between teams, quota-based admission with borrowing and preemption, and the
expected cost of training on interruptible (spot) capacity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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


# ---------------------------------------------------------------- packing work onto GPUs
MIG_SIZES = (1, 2, 3, 4, 7)          # compute slices of a 7-slice MIG GPU (A100 or H100 class)


def gpus_whole(services: dict[str, int]) -> int:
    """GPUs needed if every replica gets a whole GPU, however small it is."""
    return sum(services.values())


def gpus_mig(services: dict[str, int], slices: dict[str, int], per_gpu: int = 7) -> tuple[int, float]:
    """Pack replicas onto MIG slices: each replica needs the smallest MIG size that holds
    `slices[name]` sevenths of a GPU; first-fit decreasing over GPUs of `per_gpu` slices.
    Returns (GPUs used, share of slices that are allocated). Real MIG adds placement rules
    (which profiles can sit side by side); this ignores them, so it is a lower bound."""
    items = []
    for name, replicas in services.items():
        size = min(s for s in MIG_SIZES if s >= slices[name])
        items += [size] * replicas
    free: list[int] = []
    for size in sorted(items, reverse=True):
        for g, room in enumerate(free):
            if room >= size:
                free[g] -= size
                break
        else:
            free.append(per_gpu - size)
    used = len(free)
    return used, sum(items) / (used * per_gpu) if used else 0.0


# ---------------------------------------------------------------- batch scheduling
@dataclass
class BatchJob:
    name: str
    submit_h: float
    gpus: int
    hours: float


def schedule(jobs: list[BatchJob], capacity: int, backfill: bool) -> dict:
    """Run jobs on a cluster of `capacity` GPUs. FIFO starts jobs strictly in submission order:
    a big job at the head of the queue blocks everything behind it. With EASY backfill a
    later job may start early if it fits now and finishes before the head job's reserved
    start time, so it never delays the head (Lifka 1995). Returns waits per job, the time
    the last job ends, and GPU utilisation over that span."""
    queue = sorted(jobs, key=lambda j: j.submit_h)
    running: list[tuple[float, int]] = []          # (end time, gpus)
    start: dict[str, float] = {}
    t, pending = 0.0, []
    i = 0
    while i < len(queue) or pending:
        while i < len(queue) and queue[i].submit_h <= t:
            pending.append(queue[i])
            i += 1
        running = [(e, g) for e, g in running if e > t]
        free = capacity - sum(g for _, g in running)
        progressed = True
        while pending and progressed:
            progressed = False
            head = pending[0]
            if head.gpus <= free:
                start[head.name] = t
                running.append((t + head.hours, head.gpus))
                free -= head.gpus
                pending.pop(0)
                progressed = True
            elif backfill:
                # earliest time enough GPUs free up for the head job
                ends = sorted(running)
                avail, shadow = free, t
                for e, g in ends:
                    avail += g
                    if avail >= head.gpus:
                        shadow = e
                        break
                for j in pending[1:]:
                    if j.gpus <= free and t + j.hours <= shadow:
                        start[j.name] = t
                        running.append((t + j.hours, j.gpus))
                        free -= j.gpus
                        pending.remove(j)
                        progressed = True
                        break
        events = [e for e, _ in running if e > t]
        if i < len(queue):
            events.append(queue[i].submit_h)
        if not events:
            break
        t = min(events)
    end = max(start[j.name] + j.hours for j in jobs)
    busy = sum(j.gpus * j.hours for j in jobs)
    waits = {j.name: start[j.name] - j.submit_h for j in jobs}
    return {"waits": waits, "makespan": end, "utilisation": busy / (capacity * end)}


def make_batch_jobs(n: int, seed: int = 0) -> list[BatchJob]:
    """A day of training jobs: mostly small (1 to 8 GPUs, a few hours), some large (32 to 64 GPUs)."""
    rng = np.random.default_rng(seed)
    jobs = []
    for k in range(n):
        big = rng.random() < 0.15
        gpus = int(rng.choice([32, 48, 64])) if big else int(rng.choice([1, 2, 4, 8]))
        hours = float(np.round(rng.uniform(4, 12) if big else rng.uniform(0.5, 4), 1))
        jobs.append(BatchJob(f"job{k}", float(np.round(rng.uniform(0, 24), 1)), gpus, hours))
    return jobs


# ---------------------------------------------------------------- the golden path
REQUIRED = ("name", "team", "image", "gpus", "command")


def compile_job(spec: dict, quotas: dict[str, int]) -> dict:
    """Turn a team's short job spec into the full spec the scheduler runs, the way an
    internal platform API does: validate it, apply defaults and policies, and label it for
    cost reporting. Raises ValueError with every problem at once."""
    problems = [f"missing {k}" for k in REQUIRED if k not in spec]
    if "team" in spec and spec["team"] not in quotas:
        problems.append(f"unknown team {spec['team']}")
    if "image" in spec and ":" not in spec["image"].split("/")[-1]:
        problems.append("image must be pinned to a tag or digest")
    if "image" in spec and spec["image"].endswith(":latest"):
        problems.append("image tag 'latest' is not reproducible")
    if problems:
        raise ValueError("; ".join(problems))
    capacity = spec.get("capacity", "guaranteed")
    if spec["gpus"] > quotas[spec["team"]] and capacity == "guaranteed":
        capacity = "borrowed"                       # over quota: runs only on idle GPUs
    preemptible = capacity in ("borrowed", "spot")
    return {
        **spec,
        "capacity": capacity,
        "checkpoint": spec.get("checkpoint", {"every_min": 30, "uri": f"s3://ckpt/{spec['team']}/{spec['name']}/"})
        if preemptible else spec.get("checkpoint"),
        "max_hours": spec.get("max_hours", 72),
        "labels": {"team": spec["team"], "cost_center": spec["team"], "capacity": capacity},
    }
