"""GAN practice: DCGAN building blocks, minibatch-stddev, AdaIN and a style-based generator.

Everything here is small enough to run on a CPU. The ring-of-Gaussians GAN of
gan_toy.py is reused for the mode-coverage experiment.
"""
from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from gan_toy import d_loss, g_loss_nonsaturating, mode_report, ring_centers, sample


# ------------------------------------------------------------ minibatch standard deviation

class MinibatchStd(nn.Module):
    """Append one feature: the mean (over features) of the per-feature std across the batch.

    A batch of collapsed fakes has std near 0 on this feature while a batch of real data
    does not, so the discriminator can tell the two by looking at the whole batch, which
    is the information a per-sample discriminator is missing.
    Input (N, F) or (N, C, H, W); output has one extra feature/channel.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.sqrt(x.var(dim=0, unbiased=False) + self.eps).mean()
        shape = (x.shape[0], 1) + tuple(x.shape[2:])
        return torch.cat([x, s.expand(shape)], dim=1)


# ------------------------------------------------------------ AdaIN and a style-based generator

def adain(x: torch.Tensor, style_scale: torch.Tensor, style_bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Adaptive instance norm: normalise each (sample, channel) map, then apply the style.

    x is (N, C, H, W); style_scale and style_bias are (N, C). The output of every
    channel has mean style_bias and standard deviation about style_scale.
    """
    mu = x.mean(dim=(2, 3), keepdim=True)
    var = x.var(dim=(2, 3), unbiased=False, keepdim=True)
    xn = (x - mu) / torch.sqrt(var + eps)
    return style_scale[:, :, None, None] * xn + style_bias[:, :, None, None]


class AdaIN(nn.Module):
    """Instance norm whose scale and bias come from a style vector w by one linear layer."""

    def __init__(self, style_dim: int, channels: int):
        super().__init__()
        self.affine = nn.Linear(style_dim, 2 * channels)
        with torch.no_grad():
            self.affine.bias[:channels] = 1.0          # scale starts near 1, bias near 0
            self.affine.bias[channels:] = 0.0

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        scale, bias = self.affine(w).chunk(2, dim=1)
        return adain(x, scale, bias)


class NoiseInput(nn.Module):
    """Add per-pixel Gaussian noise scaled by a learned per-channel weight (StyleGAN noise inputs)."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        return x + self.weight * noise


class StyleGenerator(nn.Module):
    """Mapping network z -> w, a learned constant, and blocks of conv + noise + AdaIN.

    Every block is driven by the same w, so w controls the style at all resolutions.
    """

    def __init__(self, z_dim: int = 16, style_dim: int = 16, channels: int = 8, size: int = 8, n_map: int = 3):
        super().__init__()
        layers, d = [], z_dim
        for _ in range(n_map):
            layers += [nn.Linear(d, style_dim), nn.LeakyReLU(0.2)]
            d = style_dim
        self.mapping = nn.Sequential(*layers)
        self.const = nn.Parameter(torch.randn(1, channels, 4, 4))
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.noise1, self.noise2 = NoiseInput(channels), NoiseInput(channels)
        self.ada1, self.ada2 = AdaIN(style_dim, channels), AdaIN(style_dim, channels)
        self.to_img = nn.Conv2d(channels, 1, 1)
        self.size = size

    def forward(self, z: torch.Tensor, noise: tuple | None = None) -> torch.Tensor:
        return self.synthesize(self.mapping(z), noise)

    def synthesize(self, w: torch.Tensor, noise: tuple | None = None) -> torch.Tensor:
        """The generator below the mapping network: style vector w (and optional noise maps) to image."""
        x = self.const.expand(w.shape[0], -1, -1, -1)
        n1, n2 = noise if noise is not None else (None, None)
        x = self.ada1(F.leaky_relu(self.noise1(self.conv1(x), n1), 0.2), w)
        x = F.interpolate(x, scale_factor=self.size // 4, mode="nearest")
        x = self.ada2(F.leaky_relu(self.noise2(self.conv2(x), n2), 0.2), w)
        return torch.tanh(self.to_img(x))


# ------------------------------------------------------------ DCGAN blocks

def dcgan_generator(z_dim: int = 16, base: int = 16, out_channels: int = 1) -> nn.Sequential:
    """DCGAN generator for 8x8 images: no dense hidden layers, transposed conv with stride 2,
    BN + ReLU on every layer except the output, tanh at the end."""
    return nn.Sequential(
        nn.ConvTranspose2d(z_dim, 2 * base, 2, 1, 0, bias=False), nn.BatchNorm2d(2 * base), nn.ReLU(),   # 1 -> 2
        nn.ConvTranspose2d(2 * base, base, 4, 2, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU(),        # 2 -> 4
        nn.ConvTranspose2d(base, out_channels, 4, 2, 1), nn.Tanh(),                                      # 4 -> 8
    )


def dcgan_discriminator(base: int = 16, in_channels: int = 1) -> nn.Sequential:
    """DCGAN discriminator: strided convs instead of pooling, LeakyReLU, BN except on the first layer."""
    return nn.Sequential(
        nn.Conv2d(in_channels, base, 4, 2, 1), nn.LeakyReLU(0.2),                                   # 8 -> 4
        nn.Conv2d(base, 2 * base, 4, 2, 1, bias=False), nn.BatchNorm2d(2 * base), nn.LeakyReLU(0.2),   # 4 -> 2
        nn.Conv2d(2 * base, 1, 2, 1, 0), nn.Flatten(),                                              # 2 -> 1 logit
    )


# ------------------------------------------------------------ replay of old fakes

class FakeBuffer:
    """Keep a pool of past generator outputs; with probability p the discriminator sees an old fake
    instead of a fresh one (Shrivastava et al. 2017 history of refined images)."""

    def __init__(self, size: int = 512, seed: int = 0):
        self.size, self.items = size, []
        self.rng = random.Random(seed)

    def push_and_sample(self, fake: torch.Tensor, p: float = 0.5) -> torch.Tensor:
        out = []
        for f in fake.detach():
            if len(self.items) < self.size:
                self.items.append(f.clone())
                out.append(f)
            elif self.rng.random() < p:
                j = self.rng.randrange(self.size)
                out.append(self.items[j].clone())
                self.items[j] = f.clone()
            else:
                out.append(f)
        return torch.stack(out)


# ------------------------------------------------------------ ring-of-Gaussians GAN with options

class Critic(nn.Module):
    """MLP discriminator for 2-D points, optionally with a minibatch-stddev feature before the last layer."""

    def __init__(self, hidden: int = 64, mbstd: bool = False):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, hidden), nn.LeakyReLU(0.2))
        self.mbstd = MinibatchStd() if mbstd else nn.Identity()
        self.head = nn.Linear(hidden + (1 if mbstd else 0), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.mbstd(self.body(x)))


def train_ring_gan(sample_real, steps: int = 600, batch: int = 128, z_dim: int = 2, hidden: int = 16,
                   lr: float = 1e-3, mbstd: bool = False, replay: bool = False, seed: int = 0):
    """Non-saturating GAN on 2-D data with the options of this module. Returns (G, D)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    G = nn.Sequential(nn.Linear(z_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
    D = Critic(hidden, mbstd)
    og = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    od = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    buf = FakeBuffer(seed=seed) if replay else None
    for _ in range(steps):
        real = sample_real(batch, g)
        fake = G(torch.randn(batch, z_dim, generator=g)).detach()
        if buf is not None:
            fake = buf.push_and_sample(fake)
        ld = d_loss(D(real), D(fake))
        od.zero_grad(); ld.backward(); od.step()
        lg = g_loss_nonsaturating(D(G(torch.randn(batch, z_dim, generator=g))))
        og.zero_grad(); lg.backward(); og.step()
    return G, D


def coverage(G: nn.Module, n: int = 4000, z_dim: int = 2, n_modes: int = 8, radius: float = 2.0, std: float = 0.1,
             k: float = 3.0, min_count: int = 20):
    """(modes covered, high-quality fraction) for generator G on the ring."""
    covered, hq, _ = mode_report(sample(G, n, z_dim), ring_centers(n_modes, radius), std, k=k, min_count=min_count)
    return covered, hq
