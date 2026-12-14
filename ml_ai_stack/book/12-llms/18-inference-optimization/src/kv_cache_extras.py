"""Int8 KV-cache quantization and a paged (block-table) allocator (chapter 12.18, Step 11)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

from infer_opt import CachedGPT, LayerCache


# ---------------- int8 quantization of cached keys and values ----------------

def quantize_kv(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x: (batch, heads, positions, d_head). One scale per (batch, head, position) vector: absmax / 127."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127
    return torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8), scale


def dequantize_kv(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return codes.float() * scale


def kv_bytes(n_layers: int, n_heads: int, d_head: int, positions: int, quantized: bool, scale_bytes: int = 2,
             value_bytes: int = 2) -> int:
    """Cache bytes for one sequence: fp16 values, or int8 codes plus one fp16 scale per head and position."""
    per_vector = d_head + scale_bytes if quantized else d_head * value_bytes
    return 2 * n_layers * n_heads * positions * per_vector


@torch.no_grad()
def logits_with_int8_cache(model: CachedGPT, seq: torch.Tensor, prefill: int = 7) -> torch.Tensor:
    """Decode seq (1, T) with a cache whose entries are quantized the moment they are written.

    Every token the model reads from the cache has been through int8, as in a serving system that stores
    int8. Returns the logits at every position (1, T, V)."""
    logits, cache = model(seq[:, :prefill])
    cache = [(dequantize_kv(*quantize_kv(k)), dequantize_kv(*quantize_kv(v))) for k, v in cache]
    pieces = [logits]
    for t in range(prefill, seq.shape[1]):
        logits, cache = model(seq[:, t:t + 1], cache)
        pieces.append(logits)
        cache = [(torch.cat([k[:, :, :-1], dequantize_kv(*quantize_kv(k[:, :, -1:]))], dim=2),
                  torch.cat([v[:, :, :-1], dequantize_kv(*quantize_kv(v[:, :, -1:]))], dim=2)) for k, v in cache]
    return torch.cat(pieces, dim=1)


# ---------------- paged versus contiguous allocation ----------------

class PagedAllocator:
    """Fixed-size blocks and a block table per request (the PagedAttention idea)."""

    def __init__(self, n_blocks: int, block_size: int) -> None:
        self.block_size = block_size
        self.free_blocks = list(range(n_blocks))
        self.table: dict[int, list[int]] = {}
        self.tokens: dict[int, int] = {}

    def allocate(self, req: int, n_tokens: int) -> bool:
        """Add n_tokens to a request (creating it if needed). False, with no change, when blocks run out."""
        have = self.tokens.get(req, 0)
        need_blocks = -(-(have + n_tokens) // self.block_size) - len(self.table.get(req, []))
        if need_blocks > len(self.free_blocks):
            return False
        self.table.setdefault(req, []).extend(self.free_blocks.pop() for _ in range(need_blocks))
        self.tokens[req] = have + n_tokens
        return True

    def free(self, req: int) -> None:
        self.free_blocks.extend(self.table.pop(req, []))
        self.tokens.pop(req, None)

    def used_slots(self) -> int:
        return sum(len(b) for b in self.table.values()) * self.block_size

    def free_slots(self) -> int:
        return len(self.free_blocks) * self.block_size

    def stored_tokens(self) -> int:
        return sum(self.tokens.values())


class ContiguousAllocator:
    """One contiguous run of slots per request, first-fit. `reserve` slots are taken regardless of length."""

    def __init__(self, n_slots: int) -> None:
        self.n_slots = n_slots
        self.runs: dict[int, tuple[int, int]] = {}      # req -> (start, length)
        self.tokens: dict[int, int] = {}

    def allocate(self, req: int, n_tokens: int, reserve: int | None = None) -> bool:
        size = reserve or n_tokens
        cursor = 0
        for start, length in sorted(self.runs.values()):
            if start - cursor >= size:
                break
            cursor = start + length
        if cursor + size > self.n_slots:
            return False
        self.runs[req] = (cursor, size)
        self.tokens[req] = n_tokens
        return True

    def free(self, req: int) -> None:
        self.runs.pop(req, None)
        self.tokens.pop(req, None)

    def free_slots(self) -> int:
        return self.n_slots - sum(n for _, n in self.runs.values())

    def used_slots(self) -> int:
        return sum(n for _, n in self.runs.values())

    def stored_tokens(self) -> int:
        return sum(self.tokens.values())


@dataclass
class AllocationStats:
    admitted: int = 0
    refused_with_enough_total_space: int = 0     # external fragmentation: free space exists but not in one run
    refused: int = 0
    utilisation: list[float] = field(default_factory=list)   # stored tokens / slots held


def simulate_allocation(kind: str, capacity: int = 4096, block_size: int = 16, max_len: int = 512,
                        steps: int = 3000, seed: int = 0) -> AllocationStats:
    """Random arrivals with lengths 16 to max_len, and random departures, on one allocator.

    kind: "paged" (blocks of block_size), "exact" (contiguous run of exactly the request length) or
    "reserved" (contiguous run of max_len slots, since the final length is unknown at admission)."""
    rng = random.Random(seed)
    alloc = PagedAllocator(capacity // block_size, block_size) if kind == "paged" else ContiguousAllocator(capacity)
    stats, live, next_id = AllocationStats(), [], 0
    for _ in range(steps):
        if rng.random() < 0.55 or not live:
            n = rng.randint(16, max_len)
            ok = alloc.allocate(next_id, n) if kind != "reserved" else alloc.allocate(next_id, n, reserve=max_len)
            if ok:
                live.append(next_id)
                stats.admitted += 1
            else:
                stats.refused += 1
                if alloc.free_slots() >= (n if kind != "reserved" else max_len):
                    stats.refused_with_enough_total_space += 1
            next_id += 1
        else:
            alloc.free(live.pop(rng.randrange(len(live))))
        if alloc.used_slots():
            stats.utilisation.append(alloc.stored_tokens() / alloc.used_slots())
    return stats
