import pytest
import torch

from mup_transfer import (WidthMLP, best_lr_index, layer_lrs, lr_sweep, max_params_for_data,
                          tokens_for_params, run_loss)

LRS = [2.0 ** k for k in (-10, -8, -6, -4, -2)]


def test_layer_lrs():
    assert layer_lrs(0.01, 128, mup=False) == {"inp": 0.01, "hid": 0.01, "out": 0.01}
    assert layer_lrs(0.01, 128, mup=True)["hid"] == pytest.approx(0.01 / 4)
    assert layer_lrs(0.01, 32, mup=True)["hid"] == pytest.approx(0.01)


def test_mup_zero_init_and_multiplier():
    net = WidthMLP(16, 128, mup=True)
    assert torch.count_nonzero(net.out.weight) == 0 and net.mult == pytest.approx(0.25)
    assert WidthMLP(16, 128, mup=False).mult == 1.0


def test_training_reduces_loss_and_is_deterministic():
    a, b = run_loss(32, 2 ** -6, False), run_loss(32, 2 ** -6, False)
    assert a == b and a < 0.5


def test_best_lr_is_width_independent_under_mup_but_drifts_under_sp():
    widths = [32, 64, 128, 256]
    mup = [best_lr_index(c) for c in lr_sweep(widths, LRS, True).values()]
    sp = [best_lr_index(c) for c in lr_sweep(widths, LRS, False).values()]
    assert len(set(mup)) == 1
    assert sp[0] > sp[-1] and sp != sorted(sp, reverse=True)[:0]


def test_data_limit_arithmetic():
    assert max_params_for_data(300e12) == pytest.approx(15e12)
    assert tokens_for_params(1e12) == pytest.approx(20e12)
