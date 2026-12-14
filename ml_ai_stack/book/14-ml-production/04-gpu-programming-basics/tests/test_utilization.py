import pytest

from gpumodel import A100_BF16, Device
from utilization import (Kernel, busy_time_utilisation, electricity_cost_usd_per_m_tokens, energy_per_token_j, flops_per_token, mbu, mfu)

DEV2TB = Device("accelerator 2 TB/s", 312e12, 2.0e12)


def test_the_worked_example_mbu_is_0_7():
    assert mbu(7e9, 100, DEV2TB, "fp16") == pytest.approx(0.7)
    assert mbu(7e9, 100, DEV2TB, "int8") == pytest.approx(0.35)


def test_batching_raises_mfu_but_not_mbu_for_the_same_step_rate():
    one = mfu(7e9, 100, DEV2TB)
    batched = mfu(7e9, 3200, DEV2TB)
    assert batched == pytest.approx(32 * one)
    assert mbu(7e9, 3200, DEV2TB, batch=32) == pytest.approx(mbu(7e9, 100, DEV2TB))


def test_flops_per_token_and_training_factor():
    assert flops_per_token(7e9) == 14e9 and flops_per_token(7e9, training=True) == 42e9
    assert mfu(7e9, 2500, A100_BF16, training=True) == pytest.approx(42e9 * 2500 / 312e12)


def test_busy_kernel_can_have_tiny_mfu():
    k = Kernel("batch-1 matmul", 2 * 4096 * 4096, 2 * 4096 * 4096 + 2 * 4096 * 2)
    assert busy_time_utilisation(1.0, 1.0) == 1.0
    assert k.achieved_flops(DEV2TB) / DEV2TB.peak_flops < 0.01
    assert k.time(DEV2TB) == pytest.approx(k.bytes / DEV2TB.bandwidth)


def test_energy_arithmetic():
    assert energy_per_token_j(400, 100) == pytest.approx(4.0)
    # 4 J/token * 1e6 / 3.6e6 J per kWh = 1.111 kWh; at $0.12 and PUE 1.3 that is $0.1733
    assert electricity_cost_usd_per_m_tokens(400, 100, 0.12, pue=1.3) == pytest.approx(1.1111 * 0.12 * 1.3, rel=1e-3)
    assert electricity_cost_usd_per_m_tokens(400, 3000, 0.12) == pytest.approx(electricity_cost_usd_per_m_tokens(400, 100, 0.12) / 30)
