"""Run a real torch.distributed all-reduce on CPU with the gloo backend (chapter 14.5).

Usage: python gloo_demo.py WORLD_SIZE   (spawns that many local processes, prints one JSON line)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, world: int, init_file: str, out_file: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    g = torch.Generator().manual_seed(rank)
    x = torch.randn(96, generator=g)                  # this rank's "gradient"
    local = x.clone()
    dist.all_reduce(x, op=dist.ReduceOp.SUM)          # in place: x now holds the sum
    if rank == 0:
        with open(out_file, "w") as f:
            json.dump({"input_rank0": local.tolist(), "sum": x.tolist()}, f)
    dist.destroy_process_group()


def run(world: int) -> dict:
    with tempfile.TemporaryDirectory() as d:
        init, out = os.path.join(d, "init"), os.path.join(d, "out.json")
        mp.spawn(_worker, args=(world, init, out), nprocs=world, join=True)
        return json.load(open(out))


if __name__ == "__main__":
    world = int(sys.argv[1])
    res = run(world)
    ref = sum(torch.randn(96, generator=torch.Generator().manual_seed(r)) for r in range(world))
    err = float((torch.tensor(res["sum"]) - ref).abs().max())
    print(json.dumps({"world": world, "max_abs_error_vs_local_sum": err}))
