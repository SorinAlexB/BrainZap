import pytest

from cluster_plan import (Cluster, Model, choose_zero_stage, evaluate_layout, flat_ring_time,
                          hierarchical_allreduce_time, mfu, plan_3d, training_days, training_flops)
from slurm_launch import check_config, deepspeed_config, from_slurm, sbatch_script, torch_ranks

CLUSTER = Cluster(nodes=16, gpus_per_node=8, gpu_gb=80, peak_tflops=989, nvlink_gbs=450, nic_gbs=50)
MODEL = Model(layers=80, hidden=8192, heads=64, seq=4096)


def test_hierarchical_beats_flat_ring_and_matches_formula():
    n = 14e9
    flat = flat_ring_time(n, 8, 8, 50)
    hier = hierarchical_allreduce_time(n, 8, 8, 450, 50)
    assert flat == pytest.approx(2 * 63 / 64 * n / 50e9)
    assert hier == pytest.approx(2 * 7 / 8 * n / 450e9 + 2 * 7 / 8 * (n / 8) / 50e9)
    assert flat / hier > 4


def test_mfu_and_days_are_consistent():
    assert training_flops(1e9, 1e9) == 6e18
    u = mfu(7e9, 4e5, 64, 989)
    assert u == pytest.approx(6 * 7e9 * 4e5 / (64 * 989e12))
    # doubling GPUs at equal utilisation halves the days
    assert training_days(7e9, 2e12, 1024, 989, 0.4) == pytest.approx(training_days(7e9, 2e12, 512, 989, 0.4) / 2)


def test_zero_stage_choice_is_monotone():
    assert choose_zero_stage(1e9, 8, 80, 10) == "stage 0"
    assert choose_zero_stage(7e9, 8, 80, 20) == "stage 1"
    assert choose_zero_stage(70e9, 64, 80, 20) == "stage 3"
    assert choose_zero_stage(70e9, 8, 80, 20) == "stage 3 + CPU offload"


def test_illegal_layouts_are_rejected():
    assert evaluate_layout(MODEL, CLUSTER, tp=3, pp=1, global_batch=512) is None     # 3 does not divide 64 heads
    assert evaluate_layout(MODEL, CLUSTER, tp=1, pp=3, global_batch=512) is None     # nor the GPU count
    assert evaluate_layout(MODEL, CLUSTER, tp=1, pp=1, global_batch=100) is None     # batch not divisible by dp=128
    lay = evaluate_layout(MODEL, CLUSTER, tp=4, pp=8, global_batch=512)
    assert lay.tp * lay.pp * lay.dp == CLUSTER.gpus


def test_plan_prefers_tp_inside_a_node():
    layouts = plan_3d(MODEL, CLUSTER, global_batch=512)
    best = layouts[0]
    assert best.fits and best.tp <= CLUSTER.gpus_per_node and best.pp > 1
    cross = next(l for l in layouts if l.tp == 16)
    assert cross.step_s > 3 * best.step_s
    assert not next(l for l in layouts if l.tp == 1 and l.pp == 1).fits
    # fitting layouts come first
    fits = [l.fits for l in layouts]
    assert fits == sorted(fits, reverse=True)


def test_sbatch_script_has_the_launch_essentials():
    text = sbatch_script("j", nodes=4, gpus_per_node=8, hours=12, train="train.py")
    for needle in ("#SBATCH --nodes=4", "#SBATCH --gpus-per-node=8", "#SBATCH --time=12:00:00",
                   "--signal=B:USR1@300", "--requeue", "--rdzv_backend=c10d", "--nproc_per_node=8", "trap "):
        assert needle in text
    assert "--partition" not in text
    assert "#SBATCH --partition=gpu" in sbatch_script("j", 1, 8, 1, "t.py", partition="gpu")


def test_ranks_from_torchrun_and_slurm_agree():
    ranks = {torch_ranks(n, g, 3, 4)["RANK"] for n in range(3) for g in range(4)}
    assert ranks == set(range(12))
    env = {"SLURM_PROCID": "6", "SLURM_LOCALID": "2", "SLURM_NTASKS": "12", "SLURM_NODEID": "1"}
    assert from_slurm(env) == torch_ranks(1, 2, 3, 4)
    with pytest.raises(ValueError):
        torch_ranks(3, 0, 3, 4)


def test_deepspeed_batch_arithmetic_and_checks():
    cfg = deepspeed_config(world=16, micro_batch=2, grad_accum=16, stage=2, tp=2)
    assert cfg["train_batch_size"] == 2 * 16 * 8
    assert check_config(cfg, 16, tp=2) == []
    assert check_config(cfg, 16, tp=1)                   # forgetting tp is caught
    off = deepspeed_config(world=8, micro_batch=1, grad_accum=1, stage=3, offload=True)
    assert "offload_param" in off["zero_optimization"]
    bad = deepspeed_config(world=8, micro_batch=1, grad_accum=1, stage=2)
    bad["zero_optimization"]["offload_param"] = {"device": "cpu"}
    assert check_config(bad, 8) == ["offload_param needs ZeRO stage 3"]
    with pytest.raises(ValueError):
        deepspeed_config(world=10, micro_batch=1, grad_accum=1, stage=1, tp=4)
