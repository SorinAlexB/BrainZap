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


# ---------- Inception, squeeze-and-excitation, architecture costs, reversible blocks ----------

def test_inception_module_params_equal_formula_and_shape():
    from inception_module import InceptionModule, inception_params, se_params
    for args in [(192, 64, 96, 128, 16, 32, 32), (16, 4, 4, 8, 2, 4, 4)]:
        m = InceptionModule(*args)
        assert sum(p.numel() for p in m.parameters()) == inception_params(*args)
        out = m(torch.randn(2, args[0], 7, 7))
        assert out.shape == (2, args[1] + args[3] + args[5] + args[6], 7, 7)
    assert se_params(32, 4) == sum(p.numel() for p in __import__("resnet_blocks").SqueezeExcite(32, 4).parameters())


def test_squeeze_excite_equals_numpy_gate():
    from resnet_blocks import SqueezeExcite
    torch.manual_seed(1)
    se = SqueezeExcite(12, 3)
    x = torch.randn(4, 12, 5, 6)
    s = x.mean(dim=(2, 3)).numpy()
    W1, b1, W2, b2 = (p.detach().numpy() for p in (se.fc1.weight, se.fc1.bias, se.fc2.weight, se.fc2.bias))
    gate = 1 / (1 + np.exp(-(np.maximum(s @ W1.T + b1, 0) @ W2.T + b2)))
    assert np.allclose(se(x).detach().numpy(), x.numpy() * gate[:, :, None, None], atol=1e-6)
    assert gate.min() > 0 and gate.max() < 1


def test_basic_block_with_se_adds_exactly_se_params_and_default_is_unchanged():
    from inception_module import se_params
    plain, with_se = BasicBlock(32, 32), BasicBlock(32, 32, se_reduction=4)
    assert n_params(with_se) - n_params(plain) == se_params(32, 4)
    # the gate sits on the residual branch: zero-init + SE still starts as ReLU(x)
    b = BasicBlock(16, 16, zero_init=True, se_reduction=4).eval()
    x = torch.rand(2, 16, 4, 4)
    assert torch.allclose(b(x), torch.relu(x), atol=1e-6)


def test_architecture_param_counts_match_published_numbers():
    from arch_costs import count_macs, count_params, mobilenet_v1, vgg11
    assert count_params(vgg11()) == 132_863_336
    assert count_params(mobilenet_v1()) == 4_231_976
    assert count_params(resnet18()) == 11_689_512
    assert 1.80e9 < count_macs(resnet18(), (3, 224, 224)) < 1.83e9


def test_saved_activation_bytes_match_formula_for_small_cnn():
    from arch_costs import saved_activation_bytes
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
                        nn.Flatten(), nn.Linear(16 * 8 * 8, 10))
    for B in (1, 3, 7):
        assert saved_activation_bytes(net, torch.randn(B, 3, 8, 8)) == 4 * B * (3 + 8 + 16) * 64


def test_inference_memory_is_independent_of_depth_and_training_is_not():
    from arch_costs import peak_inference_bytes, saved_activation_bytes
    def stack(n):
        return nn.Sequential(*[m for _ in range(n) for m in (nn.Conv2d(4, 4, 3, padding=1), nn.ReLU())])
    x = torch.randn(2, 4, 8, 8)
    assert peak_inference_bytes(stack(2), x) == peak_inference_bytes(stack(10), x)
    assert saved_activation_bytes(stack(10), x) > 3 * saved_activation_bytes(stack(2), x)


def test_revblock_inverse_gradients_and_constant_memory():
    from arch_costs import saved_activation_bytes
    from revnet import RevBlock, reversible_forward
    torch.manual_seed(0)
    blocks = [RevBlock(8).double() for _ in range(4)]
    params = [p for b in blocks for p in b.parameters()]
    x = torch.randn(2, 8, 5, 5, dtype=torch.double, requires_grad=True)
    y = x
    for b in blocks:
        y = b(y)
    back = y.detach()
    for b in reversed(blocks):
        back = b.inverse(back)
    assert (back - x.detach()).abs().max() < 1e-12
    y.pow(2).sum().backward()
    ref, dx = [p.grad.clone() for p in params], x.grad.clone()
    for p in params:
        p.grad = None
    x2 = x.detach().clone().requires_grad_(True)
    y2 = reversible_forward(blocks, x2)
    assert torch.allclose(y, y2)
    y2.pow(2).sum().backward()
    assert all(torch.allclose(a, p.grad, atol=1e-10) for a, p in zip(ref, params))
    assert torch.allclose(dx, x2.grad, atol=1e-10)

    class S(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.bl = nn.ModuleList([RevBlock(8) for _ in range(n)])

        def forward(self, z):
            return reversible_forward(list(self.bl), z)
    xin = torch.randn(2, 8, 5, 5, requires_grad=True)
    assert saved_activation_bytes(S(2), xin) == saved_activation_bytes(S(12), xin) == xin.numel() * 4


def test_se_overhead_fraction_and_reversible_rounding_exercises():
    from resnet_solutions import rev_inverse_error, se_overhead_fraction
    for c, r in [(64, 16), (512, 16)]:
        extra = n_params(BasicBlock(c, c, se_reduction=r)) - n_params(BasicBlock(c, c))
        assert se_overhead_fraction(c, r) == pytest.approx(extra / n_params(BasicBlock(c, c)))
    assert se_overhead_fraction(512, 16) < se_overhead_fraction(64, 16)
    assert rev_inverse_error(8, torch.float64) < 1e-10
    assert rev_inverse_error(8, torch.float32) > 100 * rev_inverse_error(8, torch.float64)
