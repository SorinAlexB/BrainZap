"""Utilisation and energy for chapter 14.4: model FLOP and memory-bandwidth utilisation (MFU, MBU), why 'the GPU is busy' says
little about either, and energy per token. All devices and prices are round illustrative numbers, not a benchmark."""
from __future__ import annotations

from dataclasses import dataclass

from gpumodel import DTYPE_BYTES, Device


def flops_per_token(n_params: float, training: bool = False) -> float:
    """About 2 FLOP per parameter for a forward pass of one token (a multiply and an add), and about 6 for training
    (forward plus a backward pass that costs twice as much). Attention over long contexts adds more, ignored here."""
    return (6.0 if training else 2.0) * n_params


def mfu(n_params: float, tokens_per_s: float, device: Device, training: bool = False) -> float:
    """Model FLOP utilisation: the FLOP/s the model needs at this token rate over the device's peak FLOP/s."""
    return flops_per_token(n_params, training) * tokens_per_s / device.peak_flops


def mbu(n_params: float, tokens_per_s: float, device: Device, dtype: str = "fp16", batch: int = 1) -> float:
    """Model bandwidth utilisation for decoding: every weight is read once per step, and a step makes `batch` tokens, so the
    bytes per second are params * bytes * tokens_per_s / batch, over the peak bandwidth."""
    return n_params * DTYPE_BYTES[dtype] * tokens_per_s / batch / device.bandwidth


@dataclass(frozen=True)
class Kernel:
    """A kernel that keeps the device busy: the fraction of wall time at least one kernel runs ('GPU utilisation' in monitoring
    tools) says nothing about how much of the hardware's capability it uses."""
    name: str
    flops: float
    bytes: float

    def time(self, device: Device) -> float:
        return device.time_lower_bound(self.flops, self.bytes)

    def achieved_flops(self, device: Device) -> float:
        return self.flops / self.time(device)


def busy_time_utilisation(wall_s: float, kernel_s: float) -> float:
    return min(1.0, kernel_s / wall_s)


def energy_per_token_j(power_w: float, tokens_per_s: float) -> float:
    return power_w / tokens_per_s


def electricity_cost_usd_per_m_tokens(power_w: float, tokens_per_s: float, usd_per_kwh: float, pue: float = 1.3) -> float:
    """Electricity for a million tokens: joules per token, to kilowatt-hours (3.6e6 J), times the price and the data-centre
    overhead factor (power usage effectiveness)."""
    return energy_per_token_j(power_w, tokens_per_s) * 1e6 / 3.6e6 * usd_per_kwh * pue
