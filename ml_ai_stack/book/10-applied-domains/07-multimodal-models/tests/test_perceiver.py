import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from perceiver import (Attention, Perceiver, PerceiverIO, fourier_positions, full_attention_macs, perceiver_macs)

torch.set_num_threads(1)


def count_macs(model, *args):
    with FlopCounterMode(display=False) as fc:
        model(*args)
    return fc.get_total_flops() // 2


@pytest.mark.parametrize("n", [16, 100, 1000])
def test_output_shape_does_not_depend_on_the_number_of_inputs(n):
    torch.manual_seed(0)
    p = Perceiver(d_input=6, n_latents=8, dim=16, n_self=2).eval()
    assert p(torch.randn(3, n, 6)).shape == (3, 8, 16)


def test_perceiver_io_returns_one_output_per_query():
    torch.manual_seed(0)
    io = PerceiverIO(d_input=6, d_query=5, d_out=3, n_latents=8, dim=16).eval()
    x = torch.randn(2, 50, 6)
    for q in (1, 7, 123):
        assert io(x, torch.randn(2, q, 5)).shape == (2, q, 3)


def test_perceiver_is_permutation_invariant_over_inputs():
    torch.manual_seed(0)
    p = Perceiver(6, 8, 16).eval()
    x = torch.randn(2, 30, 6)
    perm = torch.randperm(30)
    with torch.no_grad():
        assert torch.allclose(p(x), p(x[:, perm]), atol=1e-5)          # order is only known through position features


def test_counted_multiplies_match_the_formula_and_grow_linearly_in_n():
    p = Perceiver(d_input=10, n_latents=8, dim=16, n_self=2).eval()
    mlp_macs = lambda m: m * (16 * 32 + 32 * 16)
    counts = {}
    for n in (64, 128, 256, 512):
        counted = count_macs(p, torch.randn(1, n, 10))
        counts[n] = counted
        mlps = 3 * mlp_macs(8)                                          # read block + two process blocks
        assert counted == perceiver_macs(n, 10, 8, 16, 2) + mlps
    d = [counts[b] - counts[a] for a, b in ((64, 128), (128, 256), (256, 512))]
    assert d[1] == 2 * d[0] and d[2] == 2 * d[1]                       # linear in N: doubling N doubles the increments


def test_full_self_attention_is_quadratic_while_the_perceiver_is_not():
    attn = Attention(16, 16, 16)
    x = lambda n: torch.randn(1, n, 16)
    c = {n: count_macs(attn, x(n), x(n)) for n in (100, 200)}
    assert c[100] == full_attention_macs(100, 16) and c[200] == full_attention_macs(200, 16)
    assert c[200] > 3 * c[100]                                         # quadratic part dominates: more than 3x for 2x inputs
    assert perceiver_macs(4096, 16, 32, 64, 2) < full_attention_macs(4096, 64) / 10


def test_fourier_positions_shape():
    f = fourier_positions(8, 3)
    assert f.shape == (64, 2 + 4 * 3) and f.abs().max() <= 1.0 + 1e-6
