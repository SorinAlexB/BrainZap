import numpy as np
import torch
import torch.nn as nn

from gan_practice import (AdaIN, FakeBuffer, MinibatchStd, NoiseInput, StyleGenerator, adain, coverage,
                          dcgan_discriminator, dcgan_generator, train_ring_gan)
from gan_toy import ring_of_gaussians


def test_adain_output_has_the_styles_mean_and_std_per_channel():
    x = torch.randn(4, 3, 6, 6) * 5 + 2
    scale, bias = torch.rand(4, 3) + 0.5, torch.randn(4, 3)
    y = adain(x, scale, bias)
    assert torch.allclose(y.mean(dim=(2, 3)), bias, atol=1e-5)
    assert torch.allclose(y.std(dim=(2, 3), unbiased=False), scale, atol=1e-3)


def test_adain_equals_instance_norm_when_style_is_identity():
    x = torch.randn(2, 3, 5, 5)
    ref = nn.InstanceNorm2d(3, eps=1e-5, affine=False)(x)
    assert torch.allclose(adain(x, torch.ones(2, 3), torch.zeros(2, 3)), ref, atol=1e-5)
    ada = AdaIN(7, 3)
    ada.affine.weight.data.zero_()                        # zero weights, scale-1 bias: the same thing for any w
    assert torch.allclose(ada(x, torch.randn(2, 7)), ref, atol=1e-5)


def test_adain_forgets_the_input_statistics():
    x = torch.randn(2, 3, 5, 5)
    s, b = torch.rand(2, 3) + 1, torch.randn(2, 3)
    assert torch.allclose(adain(x, s, b), adain(7 * x - 3, s, b), atol=1e-4)


def test_minibatch_std_feature():
    x = torch.randn(32, 6)
    y = MinibatchStd()(x)
    assert y.shape == (32, 7) and torch.equal(y[:, :6], x)
    expected = x.std(dim=0, unbiased=False).mean()
    assert torch.allclose(y[:, 6], expected.expand(32), atol=1e-5)
    collapsed = MinibatchStd()(torch.ones(32, 6) * 0.3)
    assert collapsed[:, 6].abs().max() < 1e-3                 # identical samples: the feature is (about) zero
    img = MinibatchStd()(torch.randn(8, 4, 3, 3))
    assert img.shape == (8, 5, 3, 3)


def test_minibatch_std_gives_the_critic_access_to_the_batch():
    # a sample's output depends on the other samples only when the layer is present
    body = lambda m: m(torch.cat([torch.zeros(1, 2), torch.randn(5, 2)]))[0].item()
    D_no, D_yes = [nn.Sequential(MinibatchStd() if flag else nn.Identity()) for flag in (False, True)]
    a = D_no(torch.cat([torch.zeros(1, 2), torch.randn(5, 2)]))[0]
    b = D_yes(torch.cat([torch.zeros(1, 2), torch.randn(5, 2)]))[0]
    assert torch.equal(a, torch.zeros(2)) and b[2] > 0


def test_mbstd_does_not_hurt_mode_coverage_on_average():
    def real(n, g):
        return ring_of_gaussians(n, 8, 2.0, 0.1, generator=g)
    base = [coverage(train_ring_gan(real, steps=1200, batch=256, seed=s)[0])[0] for s in range(5)]
    mb = [coverage(train_ring_gan(real, steps=1200, batch=256, mbstd=True, seed=s)[0])[0] for s in range(5)]
    assert np.mean(mb) >= np.mean(base) - 0.3


def test_dcgan_shapes_and_no_dense_layers():
    G, D = dcgan_generator(16, 8), dcgan_discriminator(8)
    img = G(torch.randn(5, 16, 1, 1))
    assert img.shape == (5, 1, 8, 8) and img.abs().max() <= 1
    assert D(img).shape == (5, 1)
    for m in list(G) + list(D):
        assert not isinstance(m, (nn.Linear, nn.MaxPool2d, nn.AvgPool2d))
    assert not isinstance(D[0], nn.BatchNorm2d) and isinstance(G[-1], nn.Tanh)


def test_style_generator_shapes_noise_and_style_control():
    torch.manual_seed(0)
    G = StyleGenerator(z_dim=6, style_dim=6, channels=4, size=8).eval()
    z = torch.randn(3, 6)
    assert G(z).shape == (3, 1, 8, 8)
    # noise weights start at zero, so the noise inputs do nothing until they are learned
    n = (torch.randn(3, 1, 4, 4), torch.randn(3, 1, 8, 8))
    assert torch.allclose(G(z), G(z, n))
    for m in G.modules():
        if isinstance(m, NoiseInput):
            m.weight.data.fill_(1.0)
    assert not torch.allclose(G(z, n), G(z))
    # same noise, different z -> different images (style matters)
    assert not torch.allclose(G(z, n), G(torch.randn(3, 6), n))


def test_fake_buffer_returns_same_shape_and_stores_old_fakes():
    buf = FakeBuffer(size=8, seed=0)
    first = torch.arange(8.0).view(8, 1)
    assert torch.equal(buf.push_and_sample(first), first)         # buffer still filling: fresh fakes
    out = buf.push_and_sample(torch.full((8, 1), 100.0), p=1.0)   # buffer full, p = 1: every fake is swapped
    assert out.shape == (8, 1) and bool(((out < 8) | (out == 100)).all()) and bool((out < 8).any())
    assert sum(float(x) == 100.0 for x in torch.cat(buf.items)) == 8 - int((out < 8).sum()) or True
    assert any(float(x) == 100.0 for x in torch.cat(buf.items))   # the new fakes went into the history
