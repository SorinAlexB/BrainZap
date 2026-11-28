"""Mixed-precision numerics shown on a CPU with float16 and bfloat16 (chapter 14.4)."""
from __future__ import annotations

import torch

TORCH_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
# Significant bits including the implicit leading one.
PRECISION_BITS = {"fp32": 24, "fp16": 11, "bf16": 8}


def unit_roundoff(name: str) -> float:
    """u = 2^-p: the largest relative error of rounding a real in range to this format."""
    return 2.0 ** -PRECISION_BITS[name]


def format_facts(name: str) -> dict[str, float]:
    f = torch.finfo(TORCH_DTYPES[name])
    return {"bits": f.bits, "max": float(f.max), "smallest_normal": float(f.smallest_normal),
            "eps": float(f.eps), "unit_roundoff": unit_roundoff(name)}


def smallest_subnormal(name: str) -> float:
    """Smallest positive value: 2^(emin - (p - 1)) with emin the minimum normal exponent."""
    f = torch.finfo(TORCH_DTYPES[name])
    emin = int(round(torch.log2(torch.tensor(f.smallest_normal, dtype=torch.float64)).item()))
    return 2.0 ** (emin - (PRECISION_BITS[name] - 1))


def round_to(x: torch.Tensor, name: str) -> torch.Tensor:
    """Round to the format and return as float32 so errors can be measured."""
    return x.to(TORCH_DTYPES[name]).to(torch.float32)


def max_relative_error(x: torch.Tensor, name: str) -> float:
    return float(((round_to(x, name) - x).abs() / x.abs()).max())


def stall_point(name: str, limit: int = 100_000) -> int:
    """Add 1.0 to a running sum in this format until the sum stops changing; return it."""
    dt = TORCH_DTYPES[name]
    one = torch.tensor(1.0, dtype=dt)
    s = torch.tensor(0.0, dtype=dt)
    for _ in range(limit):
        t = s + one
        if t == s:
            return int(s)
        s = t
    raise RuntimeError("did not stall within limit")


def sequential_sum(values: torch.Tensor, acc: str) -> float:
    """Sum left to right, rounding to the accumulator format after every addition."""
    dt = TORCH_DTYPES[acc]
    s = torch.tensor(0.0, dtype=dt)
    for v in values.to(dt):
        s = s + v
    return float(s)


class DynamicLossScaler:
    """Dynamic loss scaling as used with float16 training.

    Gradients are computed from `loss * scale` so tiny values do not underflow, then
    divided by `scale` before the update. If any gradient is inf or NaN the step is
    skipped and the scale is cut; after `growth_interval` clean steps it is raised.
    The defaults mirror torch.amp.GradScaler (growth 2, backoff 0.5, interval 2000).
    """

    def __init__(self, init_scale: float = 2.0 ** 16, growth_factor: float = 2.0,
                 backoff_factor: float = 0.5, growth_interval: int = 2000):
        self.scale = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self._clean = 0

    def update(self, found_inf: bool) -> bool:
        """Record one step. Returns True if the optimizer step should be applied."""
        if found_inf:
            self.scale *= self.backoff_factor
            self._clean = 0
            return False
        self._clean += 1
        if self._clean == self.growth_interval:
            self.scale *= self.growth_factor
            self._clean = 0
        return True


def has_inf_or_nan(tensors) -> bool:
    return any(not torch.isfinite(t).all() for t in tensors)
