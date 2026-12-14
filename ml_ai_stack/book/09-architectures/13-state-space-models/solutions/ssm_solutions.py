"""Reference solutions for the chapter 9.13 exercises.

Exercise 1 (by hand). Scalar SSM x' = -a x + u with a > 0. Zero-order hold gives
Abar = exp(-a delta), Bbar = (1 - exp(-a delta)) / a. The state forgets half of its
past after k steps with Abar^k = 1/2, i.e. k = ln 2 / (a delta). Halving delta
doubles the memory length measured in steps.

Exercise 2 (written part). K_j = c Abar^j Bbar is geometric, so sum_j K_j = c Bbar / (1 - Abar)
= c / a for ZOH, whatever delta is. The DC gain belongs to the continuous system,
not to the sampling step.

Exercise 3 (written part). Forward Euler gives Abar = 1 - a delta, stable only when
|1 - a delta| < 1, i.e. delta < 2 / a. ZOH gives exp(-a delta) in (0, 1) for every
delta > 0: stable for any step size when the continuous system is stable.

Exercise 4 (written part). The same continuous system sampled twice as fast with half
the step size gives, at the shared time points, nearly the same outputs; this is why
delta acts as a resolution knob (S4 uses it to change sampling rate without retraining).
The match is approximate: the input is held constant within each step (the hold in
"zero-order hold"), and the held version of a smooth signal converges to it as delta -> 0.

Exercise 5 (written part). If delta_t, B_t, C_t do not depend on t, the selective
recurrence is linear and time-invariant, so it is a convolution with kernel
K_j = sum_n c_n exp(delta a_n)^j delta b_n.
"""
from __future__ import annotations

import numpy as np
import torch

from ssm_scratch import discretize_zoh, ssm_recurrent


def scalar_zoh(a: float, delta: float) -> tuple[float, float]:
    """(Abar, Bbar) for x' = -a x + u, a > 0."""
    abar = float(np.exp(-a * delta))
    return abar, (1 - abar) / a


def half_life_steps(a: float, delta: float) -> float:
    """Number of discrete steps after which Abar^k = 1/2."""
    return float(np.log(2) / (a * delta))


def dc_gain(a: float, delta: float, c: float = 1.0) -> float:
    """sum_j K_j for the scalar ZOH system, computed from the discrete parameters."""
    abar, bbar = scalar_zoh(a, delta)
    return c * bbar / (1 - abar)


def spectral_radius_euler_vs_zoh(a: float, delta: float) -> tuple[float, float]:
    """|Abar| for forward Euler and for ZOH on x' = -a x + u."""
    return abs(1 - a * delta), float(np.exp(-a * delta))


def output_at_rate(a: np.ndarray, b: np.ndarray, c: np.ndarray, delta: float, t_end: float, freq: float) -> np.ndarray:
    """Outputs at times delta, 2 delta, ... for the input sin(2 pi freq t) sampled at step delta."""
    steps = int(round(t_end / delta))
    t = np.arange(1, steps + 1) * delta
    u = np.sin(2 * np.pi * freq * t)
    abar, bbar = discretize_zoh(a, b, delta)
    return ssm_recurrent(abar, bbar, c, u)


def selective_kernel(delta: float, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, length: int) -> torch.Tensor:
    """Kernel of a selective SSM whose delta, B, C are constant: K_j = sum_n c_n exp(delta a_n)^j delta b_n.

    a, b, c have shape (N,); the SSM has one channel.
    """
    j = torch.arange(length, dtype=a.dtype)
    return ((c * delta * b)[:, None] * torch.exp(delta * a)[:, None] ** j).sum(0)
