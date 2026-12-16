"""Launching a multi-node job: Slurm batch scripts, rank variables and a DeepSpeed config.

Nothing here talks to a cluster. The functions build the text and dictionaries a real
launch uses, and check the invariants that break real launches.
"""
from __future__ import annotations


def sbatch_script(job: str, nodes: int, gpus_per_node: int, hours: int, train: str,
                  cpus_per_gpu: int = 8, partition: str | None = None, port: int = 29500) -> str:
    """A batch script that runs one torchrun per node; torchrun starts one process per GPU.

    The first host of the allocation is the rendezvous point. On a time limit or preemption
    Slurm sends USR1 to the batch shell 5 minutes early; the trap asks the trainer to
    checkpoint (it watches for the file) and requeues the job, which resumes from it.
    """
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={job}",
             f"#SBATCH --nodes={nodes}",
             "#SBATCH --ntasks-per-node=1",
             f"#SBATCH --gpus-per-node={gpus_per_node}",
             f"#SBATCH --cpus-per-task={cpus_per_gpu * gpus_per_node}",
             f"#SBATCH --time={hours:02d}:00:00"]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    lines += ["#SBATCH --requeue",
              "#SBATCH --signal=B:USR1@300",
              "#SBATCH --output=%x-%j.out",
              "",
              'trap \'touch "checkpoint_now"; scontrol requeue "$SLURM_JOB_ID"\' USR1',
              'head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)',
              "",
              "srun torchrun \\",
              "  --nnodes=$SLURM_NNODES \\",
              f"  --nproc_per_node={gpus_per_node} \\",
              "  --rdzv_id=$SLURM_JOB_ID \\",
              "  --rdzv_backend=c10d \\",
              f"  --rdzv_endpoint=$head:{port} \\",
              f"  {train} &",
              "wait"]
    return "\n".join(lines) + "\n"


def torch_ranks(node_id: int, local_rank: int, nodes: int, gpus_per_node: int) -> dict[str, int]:
    """The variables torchrun gives each process (or that you derive from SLURM_* with one task per GPU)."""
    if not (0 <= node_id < nodes and 0 <= local_rank < gpus_per_node):
        raise ValueError("node or local rank out of range")
    return {"RANK": node_id * gpus_per_node + local_rank, "LOCAL_RANK": local_rank,
            "WORLD_SIZE": nodes * gpus_per_node, "NODE_RANK": node_id}


def from_slurm(env: dict[str, str]) -> dict[str, int]:
    """Map the variables srun sets for one task per GPU to the ones torch.distributed reads."""
    return {"RANK": int(env["SLURM_PROCID"]), "LOCAL_RANK": int(env["SLURM_LOCALID"]),
            "WORLD_SIZE": int(env["SLURM_NTASKS"]), "NODE_RANK": int(env["SLURM_NODEID"])}


def deepspeed_config(world: int, micro_batch: int, grad_accum: int, stage: int,
                     offload: bool = False, tp: int = 1, pp: int = 1) -> dict:
    """A minimal DeepSpeed config. The global batch counts data-parallel ranks only."""
    if world % (tp * pp):
        raise ValueError("world size must be a multiple of tp * pp")
    if stage not in (0, 1, 2, 3):
        raise ValueError("ZeRO stage is 0, 1, 2 or 3")
    dp = world // (tp * pp)
    zero: dict = {"stage": stage, "overlap_comm": True, "contiguous_gradients": True}
    if offload:
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
        if stage == 3:
            zero["offload_param"] = {"device": "cpu", "pin_memory": True}
    return {"train_batch_size": micro_batch * grad_accum * dp,
            "train_micro_batch_size_per_gpu": micro_batch,
            "gradient_accumulation_steps": grad_accum,
            "bf16": {"enabled": True},
            "gradient_clipping": 1.0,
            "zero_optimization": zero}


def check_config(cfg: dict, world: int, tp: int = 1, pp: int = 1) -> list[str]:
    """Problems that would stop a launch or silently change the recipe."""
    problems = []
    dp = world // (tp * pp)
    want = cfg["train_micro_batch_size_per_gpu"] * cfg["gradient_accumulation_steps"] * dp
    if cfg["train_batch_size"] != want:
        problems.append(f"train_batch_size {cfg['train_batch_size']} != micro x accum x dp = {want}")
    zero = cfg.get("zero_optimization", {})
    if "offload_param" in zero and zero.get("stage") != 3:
        problems.append("offload_param needs ZeRO stage 3")
    if cfg.get("bf16", {}).get("enabled") and cfg.get("fp16", {}).get("enabled"):
        problems.append("bf16 and fp16 both enabled")
    return problems
