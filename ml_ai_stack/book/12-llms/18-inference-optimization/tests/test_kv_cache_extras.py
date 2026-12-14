import pytest
import torch

from infer_opt import CachedGPT, GPTConfig
from kv_cache_extras import (ContiguousAllocator, PagedAllocator, dequantize_kv, kv_bytes, logits_with_int8_cache,
                             quantize_kv, simulate_allocation)


def test_quantize_kv_error_bound_and_scale_shape():
    x = torch.randn(2, 4, 9, 16, generator=torch.Generator().manual_seed(0))
    codes, scale = quantize_kv(x)
    assert codes.dtype == torch.int8 and scale.shape == (2, 4, 9, 1)
    err = (dequantize_kv(codes, scale) - x).abs()
    assert (err <= scale / 2 + 1e-6).all()


def test_kv_bytes_formula():
    assert kv_bytes(2, 4, 16, 64, quantized=False) == 2 * 2 * 4 * 64 * 32
    assert kv_bytes(2, 4, 16, 64, quantized=True) == 2 * 2 * 4 * 64 * 18
    assert kv_bytes(32, 8, 128, 1000, True) / kv_bytes(32, 8, 128, 1000, False) == pytest.approx(130 / 256)


def test_int8_cache_logits_stay_close():
    torch.manual_seed(0)
    model = CachedGPT(GPTConfig(vocab_size=20, context_length=64, d_model=32, n_heads=2, n_layers=2))
    seq = torch.randint(0, 20, (1, 40))
    with torch.no_grad():
        ref, _ = model(seq)
    got = logits_with_int8_cache(model, seq)
    assert got.shape == ref.shape and (got - ref).abs().max() < 0.05


def test_paged_allocator_never_double_allocates():
    a = PagedAllocator(8, 4)
    assert a.allocate(1, 6) and a.allocate(2, 9)           # 2 blocks and 3 blocks
    assert a.allocate(1, 3)                                # 9 tokens: now 3 blocks
    blocks = [b for t in a.table.values() for b in t]
    assert len(blocks) == len(set(blocks)) == 6
    assert not a.allocate(3, 100) and a.tokens.get(3) is None   # refused without side effects
    a.free(1)
    assert a.free_slots() == (8 - 3) * 4 and sorted(a.free_blocks + a.table[2]) == list(range(8))


def test_contiguous_allocator_fragments():
    c = ContiguousAllocator(100)
    for i in range(4):
        assert c.allocate(i, 25)
    c.free(0)
    c.free(2)
    assert c.free_slots() == 50 and not c.allocate(9, 40)      # 50 free in total, but no run of 40
    assert c.allocate(9, 25)


def test_paged_wastes_less_and_refuses_less_than_contiguous():
    paged = simulate_allocation("paged", seed=1)
    exact = simulate_allocation("exact", seed=1)
    reserved = simulate_allocation("reserved", seed=1)
    assert paged.refused_with_enough_total_space == 0 and exact.refused_with_enough_total_space > 0
    mean = lambda s: sum(s.utilisation) / len(s.utilisation)
    assert mean(paged) > mean(reserved) + 0.2
    assert paged.admitted >= reserved.admitted
