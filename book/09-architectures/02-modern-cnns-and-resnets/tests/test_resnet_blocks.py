import numpy as np
import pytest
import torch
from torch import nn

from resnet_blocks import (BasicBlock, Bottleneck, DigitsResNet, basic_block_numpy, fit, load_digits_images,
                           n_params, resnet18)
from resnet_solutions import basic_vs_bottleneck_weights, chain_jacobian_norms, circular_gap_net, fold_batchnorm


def _randomize_bn(module: nn.Module, seed: int = 0) -> None:
    """Give every BatchNorm non-trivial affine parameters and running statistics."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.weight.copy_(torch.rand(m.num_features, generator=g) + 0.5)
                m.bias.copy_(torch.randn(m.num_features, generator=g))
                m.running_mean.copy_(torch.randn(m.num_features, generator=g))
                m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)


@pytest.mark.parametrize("c_in,c_out,stride,residual", [(8, 8, 1, True), (8, 16, 2, True), (8, 16, 1, True),
                                                        (8, 8, 1, False), (4, 8, 2, False)])
def test_block_matches_numpy_math(c_in, c_out, stride, residual):
    torch.manual_seed(0)
    block = BasicBlock(c_in, c_out, stride, residual=residual).double().eval()
    _randomize_bn(block)
    x = torch.randn(2, c_in, 9, 9, dtype=torch.float64)
    with torch.no_grad():
        ref = block(x).numpy()
    np.testing.assert_allclose(basic_block_numpy(x.numpy(), block), ref, atol=1e-10)


def test_output_shapes():
    x = torch.randn(3, 8, 10, 10)
    assert BasicBlock(8, 8)(x).shape == (3, 8, 10, 10)
    assert BasicBlock(8, 16, stride=2)(x).shape == (3, 16, 5, 5)
    assert Bottleneck(8, 2)(x).shape == x.shape
    assert DigitsResNet(3)(torch.zeros(4, 1, 8, 8)).shape == (4, 10)


def test_projection_only_when_needed():
    assert isinstance(BasicBlock(8, 8).shortcut, nn.Identity)
    assert not isinstance(BasicBlock(8, 16).shortcut, nn.Identity)
    assert not isinstance(BasicBlock(8, 8, stride=2).shortcut, nn.Identity)


def test_zero_init_block_is_identity_on_nonnegative_input():
    torch.manual_seed(0)
    block = BasicBlock(8, 8, zero_init=True).eval()
    x = torch.rand(2, 8, 6, 6)               # non-negative, so the final ReLU leaves it alone
    with torch.no_grad():
        torch.testing.assert_close(block(x), x)


def test_plain_and_residual_have_same_parameter_count():
    assert n_params(DigitsResNet(5, residual=True)) == n_params(DigitsResNet(5, residual=False))


def test_residual_trains_faster_than_plain_when_deep():
    X_tr, y_tr, _, _ = load_digits_images()
    X, y = X_tr[:512], y_tr[:512]
    losses = {}
    for res in (False, True):
        torch.manual_seed(0)
        losses[res] = fit(DigitsResNet(10, residual=res), X, y, epochs=3, lr=1e-3)[-1]
    assert losses[True] < 0.6 * losses[False]


def test_resnet18_parameter_count_matches_published_model():
    # torchvision.models.resnet18() has 11,689,512 parameters.
    assert n_params(resnet18()) == 11_689_512


# ---- exercise solutions -------------------------------------------------------------------

def test_bottleneck_weight_count_matches_module():
    basic, bottle = basic_vs_bottleneck_weights(256, 64)
    assert basic == 1_179_648 and bottle == 69_632
    convs = sum(m.weight.numel() for m in Bottleneck(256, 64).modules() if isinstance(m, nn.Conv2d))
    assert convs == bottle


def test_fold_batchnorm():
    torch.manual_seed(0)
    for bias in (False, True):
        conv = nn.Conv2d(3, 5, 3, padding=1, stride=2, bias=bias).double()
        bn = nn.BatchNorm2d(5).double()
        _randomize_bn(bn)
        bn.eval()
        x = torch.randn(2, 3, 9, 9, dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(fold_batchnorm(conv, bn)(x), bn(conv(x)))


def test_circular_gap_net_is_shift_invariant():
    net = circular_gap_net().double()
    x = torch.randn(4, 1, 8, 8, dtype=torch.float64)
    with torch.no_grad():
        out = net(x)
        for shift, dim in [(1, 3), (3, 2), (-2, 3)]:
            torch.testing.assert_close(net(torch.roll(x, shift, dim)), out)


def test_chain_jacobians():
    plain, resid = chain_jacobian_norms(depth=30)
    assert plain < 1e-20
    assert 0.3 < resid < 5
