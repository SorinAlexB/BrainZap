"""A distributed file system in miniature (chapter 15.9): blocks, replica placement,
XOR parity as the simplest erasure code, data-local task scheduling, and the
arithmetic of retrying one task versus restarting a whole job."""
from __future__ import annotations

import itertools
import random


def split_file(data: bytes, block_size: int) -> list[bytes]:
    """Cut a file into fixed-size blocks (the last one is padded with zeros so XOR works)."""
    blocks = [data[i:i + block_size] for i in range(0, len(data), block_size)]
    if blocks and len(blocks[-1]) < block_size:
        blocks[-1] = blocks[-1] + bytes(block_size - len(blocks[-1]))
    return blocks


def place_replicas(n_blocks: int, nodes: list[str], replication: int, seed: int = 0) -> dict[int, set[str]]:
    """Put every block on `replication` different nodes, chosen at random."""
    if replication > len(nodes):
        raise ValueError("more replicas than nodes")
    rng = random.Random(seed)
    return {b: set(rng.sample(nodes, replication)) for b in range(n_blocks)}


def unreadable_blocks(placement: dict[int, set[str]], dead: set[str]) -> list[int]:
    """Blocks with no replica on a live node."""
    return [b for b, where in placement.items() if where <= dead]


def count_fatal_failure_sets(placement: dict[int, set[str]], nodes: list[str], k: int) -> tuple[int, int]:
    """Over every set of k failed nodes: how many lose at least one block? Returns (fatal sets, all sets)."""
    sets = list(itertools.combinations(nodes, k))
    return sum(bool(unreadable_blocks(placement, set(s))) for s in sets), len(sets)


def xor_blocks(blocks: list[bytes]) -> bytes:
    out = bytearray(len(blocks[0]))
    for b in blocks:
        for i, x in enumerate(b):
            out[i] ^= x
    return bytes(out)


def make_stripe(data_blocks: list[bytes]) -> list[bytes]:
    """k data blocks plus one parity block: their XOR. Any single lost block is the XOR of the others."""
    return data_blocks + [xor_blocks(data_blocks)]


def recover_stripe(stripe: list[bytes | None]) -> list[bytes]:
    """Rebuild the one missing block of a stripe (None marks it); fails if two are missing."""
    missing = [i for i, b in enumerate(stripe) if b is None]
    if len(missing) > 1:
        raise ValueError("XOR parity can repair only one lost block")
    if missing:
        stripe = list(stripe)
        stripe[missing[0]] = xor_blocks([b for b in stripe if b is not None])
    return list(stripe)


def storage_overhead_replication(copies: int) -> float:
    """Extra bytes stored per byte of data."""
    return copies - 1.0


def storage_overhead_parity(k: int, parity: int = 1) -> float:
    return parity / k


def schedule_map_tasks(placement: dict[int, set[str]], nodes: list[str], slots_per_node: int,
                       prefer_local: bool, seed: int = 0) -> dict[str, int]:
    """One map task per block. Each node can run `slots_per_node` tasks in this wave.
    A task is data-local if it runs on a node that stores its block. With
    prefer_local the scheduler first looks for a free slot on a replica holder."""
    rng = random.Random(seed)
    free = {n: slots_per_node for n in nodes}
    local = remote = 0
    order = list(placement)
    rng.shuffle(order)
    for b in order:
        candidates = [n for n in placement[b] if free[n] > 0] if prefer_local else []
        if candidates:
            n = rng.choice(sorted(candidates))
        else:
            open_nodes = sorted(n for n in nodes if free[n] > 0)
            if not open_nodes:
                break
            n = rng.choice(open_nodes)
        free[n] -= 1
        if n in placement[b]:
            local += 1
        else:
            remote += 1
    return {"local": local, "remote": remote}


# ---------------------------------------------------- designing for frequent faults

def survival_probability(p_task: float, n_tasks: int) -> float:
    """Chance that none of `n_tasks` independent tasks is preempted."""
    return (1.0 - p_task) ** n_tasks


def expected_task_runs(p_task: float, n_tasks: int, per_task_retry: bool) -> float:
    """Expected number of task executions to finish the job.
    Retrying only the failed task: each task needs 1/(1-p) runs on average.
    Restarting the whole job on any failure: the job needs 1/(1-p)^n attempts of n tasks each
    (this counts a full attempt as n runs, a slight overcount because a failed attempt stops early)."""
    if per_task_retry:
        return n_tasks / (1.0 - p_task)
    return n_tasks / survival_probability(p_task, n_tasks)


def simulate_attempts(p_task: float, n_tasks: int, per_task_retry: bool, trials: int, seed: int = 0) -> float:
    """Monte Carlo of the same quantity; a whole-job attempt stops at its first failed task."""
    rng = random.Random(seed)
    total = 0
    for _ in range(trials):
        if per_task_retry:
            for _ in range(n_tasks):
                total += 1
                while rng.random() < p_task:
                    total += 1
        else:
            done = False
            while not done:
                done = True
                for _ in range(n_tasks):
                    total += 1
                    if rng.random() < p_task:
                        done = False
                        break
    return total / trials
