"""Hosted API versus self-hosting an open-weight model (chapter 13.14, Step 8).

Every price, throughput and overhead below is ILLUSTRATIVE: round numbers in the range of recent public figures, chosen
to show the shape of the trade-off. Replace them with your own quotes before deciding anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from llm_cost import Price

HOURS_PER_MONTH = 730
BYTES = {"fp16": 2.0, "int8": 1.0, "4bit": 0.5}


def weights_gb(params_billion: float, precision: str = "fp16") -> float:
    """Memory for the weights: parameters times bytes per weight (1e9 parameters at 2 bytes is 2 GB)."""
    return params_billion * BYTES[precision]


def kv_cache_gb(layers: int, kv_heads: int, head_dim: int, context: int, batch: int, precision: str = "fp16") -> float:
    """Key-value cache: 2 (keys and values) x layers x kv heads x head dim x context x batch x bytes per value."""
    return 2 * layers * kv_heads * head_dim * context * batch * BYTES[precision] / 1e9


def gpus_needed(total_gb: float, gpu_gb: float = 80.0, headroom: float = 0.9) -> int:
    """GPUs of `gpu_gb` memory, of which only `headroom` can hold weights and cache (the rest is runtime overhead)."""
    return math.ceil(total_gb / (gpu_gb * headroom))


@dataclass(frozen=True)
class SelfHost:
    """One serving setup. All numbers illustrative."""
    name: str
    gpus_per_replica: int
    gpu_usd_per_hour: float = 2.50
    tokens_per_s_per_replica: float = 2000.0       # aggregate generation throughput at the chosen batch size
    utilization: float = 0.4                       # share of the month the replica is busy on average
    ops_usd_per_month: float = 1500.0              # monitoring, upgrades, on-call, fraction of an engineer

    def replica_monthly_usd(self) -> float:
        return self.gpus_per_replica * self.gpu_usd_per_hour * HOURS_PER_MONTH

    def replica_capacity_m_tokens(self) -> float:
        """Million tokens a replica can serve in a month at its utilisation."""
        return self.tokens_per_s_per_replica * 3600 * HOURS_PER_MONTH * self.utilization / 1e6

    def monthly_usd(self, volume_m_tokens: float) -> float:
        """Cost to serve a monthly volume (million tokens): enough replicas for the volume, plus the ops cost."""
        replicas = max(1, math.ceil(volume_m_tokens / self.replica_capacity_m_tokens()))
        return replicas * self.replica_monthly_usd() + self.ops_usd_per_month


def blended_price(price: Price, input_share: float = 0.75) -> float:
    """Dollars per million tokens for a mix of `input_share` input tokens and the rest output tokens."""
    return input_share * price.input + (1 - input_share) * price.output


def api_monthly_usd(volume_m_tokens: float, price: Price, input_share: float = 0.75) -> float:
    return volume_m_tokens * blended_price(price, input_share)


def breakeven_volume(host: SelfHost, price: Price, input_share: float = 0.75, limit_m: float = 1e6) -> float | None:
    """Smallest monthly volume (million tokens) at which self-hosting costs no more than the API, found by scanning
    in steps of 1% of one replica's capacity. None if self-hosting never catches up below `limit_m`."""
    step = host.replica_capacity_m_tokens() / 100
    v = step
    while v <= limit_m:
        if host.monthly_usd(v) <= api_monthly_usd(v, price, input_share):
            return v
        v += step
    return None


def breakeven_single_replica(fixed_monthly_usd: float, usd_per_m_tokens: float) -> float:
    """The closed form for the volume where one always-on replica breaks even: fixed cost divided by the API price per
    million tokens (valid while the volume fits in the replica's capacity)."""
    return fixed_monthly_usd / usd_per_m_tokens
