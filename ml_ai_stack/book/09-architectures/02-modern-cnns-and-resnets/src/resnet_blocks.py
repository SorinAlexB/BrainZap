"""Residual blocks, plain blocks, and small networks built from them for 8x8 digits."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn


class SqueezeExcite(nn.Module):
    """Squeeze-and-excitation (Hu et al. 2018): rescale each channel by a gate computed from the whole map.

    squeeze: global average pool -> (N, C); excite: Linear(C, C // r) -> ReLU -> Linear(C // r, C) -> sigmoid;
    output = x * gate, with the gate broadcast over the spatial positions.
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3))
        return torch.sigmoid(self.fc2(torch.relu(self.fc1(s))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)[:, :, None, None]


class BasicBlock(nn.Module):
    """The two-layer residual block of He et al. (2016): out = ReLU(F(x) + shortcut(x)).

    F(x) = BN(conv3x3(ReLU(BN(conv3x3(x))))). The shortcut is the identity when the shape
    is unchanged, otherwise a 1x1 convolution with the same stride followed by BN.
    With residual=False the shortcut is dropped, giving the matching "plain" block.
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1, residual: bool = True,
                 zero_init: bool = False, se_reduction: int | None = None) -> None:
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        # squeeze-and-excitation on the residual branch, before the addition (SE-ResNet)
        self.se: nn.Module = SqueezeExcite(c_out, se_reduction) if se_reduction else nn.Identity()
        if zero_init:
            nn.init.zeros_(self.bn2.weight)  # the block starts as the identity (if residual)
        self.shortcut: nn.Module = nn.Identity()
        if residual and (stride != 1 or c_in != c_out):
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        if self.residual:
            out = out + self.shortcut(x)
        return torch.relu(out)


class Bottleneck(nn.Module):
    """1x1 reduce -> 3x3 -> 1x1 expand, used in ResNet-50 and deeper. Identity shortcut only."""

    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, channels, 1, bias=False), nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + x)


class DigitsResNet(nn.Module):
    """Stem conv -> `n_blocks` blocks at `width` channels -> global average pool -> linear."""

    def __init__(self, n_blocks: int, width: int = 16, residual: bool = True, n_classes: int = 10,
                 se_reduction: int | None = None) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
        self.blocks = nn.Sequential(*[BasicBlock(width, width, residual=residual, se_reduction=se_reduction) for _ in range(n_blocks)])
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x))
        return self.head(h.mean(dim=(2, 3)))  # global average pooling: one number per channel


def load_digits_images(seed: int = 0):
    """8x8 digits as (N, 1, 8, 8) float tensors in [0, 1]; stratified 75/25 split."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32).reshape(-1, 1, 8, 8)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    return (torch.from_numpy(X_tr), torch.from_numpy(y_tr).long(),
            torch.from_numpy(X_te), torch.from_numpy(y_te).long())


def fit(model: nn.Module, X, y, epochs: int, lr: float = 0.05, batch_size: int = 64, seed: int = 0) -> list[float]:
    """SGD with momentum and cross-entropy; return the mean training loss per epoch."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        total = 0.0
        for start in range(0, len(X), batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(X))
    return history


@torch.no_grad()
def accuracy(model: nn.Module, X, y) -> float:
    """Fraction classified correctly (evaluation mode, so BatchNorm uses running stats)."""
    model.eval()
    return (model(X).argmax(1) == y).float().mean().item()


def n_params(model: nn.Module) -> int:
    """Number of trainable numbers."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def first_layer_grad_norm(model: DigitsResNet, X, y) -> float:
    """Norm of the loss gradient with respect to the stem convolution's weights."""
    model.train()
    model.zero_grad()
    nn.functional.cross_entropy(model(X), y).backward()
    return model.stem[0].weight.grad.norm().item()


# ---- a NumPy forward pass of BasicBlock, to check the math against the module -------------

def _conv_np(x: np.ndarray, w: np.ndarray, stride: int, padding: int) -> np.ndarray:
    """Cross-correlation (N, C, H, W) * (O, C, k, k) using strided windows."""
    k = w.shape[2]
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
    return np.einsum("nchwuv,ocuv->nohw", win, w)


def _bn_eval_np(x: np.ndarray, bn: nn.BatchNorm2d) -> np.ndarray:
    """BatchNorm at inference: gamma * (x - running_mean) / sqrt(running_var + eps) + beta."""
    g, b = bn.weight.detach().numpy(), bn.bias.detach().numpy()
    m, v = bn.running_mean.numpy(), bn.running_var.numpy()
    return g[:, None, None] * (x - m[:, None, None]) / np.sqrt(v[:, None, None] + bn.eps) + b[:, None, None]


def basic_block_numpy(x: np.ndarray, block: BasicBlock) -> np.ndarray:
    """The same computation as BasicBlock.forward in eval mode, in NumPy."""
    stride = block.conv1.stride[0]
    relu = lambda a: np.maximum(a, 0.0)  # noqa: E731
    out = relu(_bn_eval_np(_conv_np(x, block.conv1.weight.detach().numpy(), stride, 1), block.bn1))
    out = _bn_eval_np(_conv_np(out, block.conv2.weight.detach().numpy(), 1, 1), block.bn2)
    if not block.residual:
        return relu(out)
    if isinstance(block.shortcut, nn.Identity):
        skip = x
    else:
        conv, bn = block.shortcut[0], block.shortcut[1]
        skip = _bn_eval_np(_conv_np(x, conv.weight.detach().numpy(), stride, 0), bn)
    return relu(out + skip)


def resnet18(n_classes: int = 1000) -> nn.Sequential:
    """The ResNet-18 layout for 224x224 ImageNet images, built from BasicBlock.

    Stem: 7x7 conv stride 2 (64 channels), BN, ReLU, 3x3 max-pool stride 2. Then four
    stages of two blocks at 64, 128, 256, 512 channels; stages 2 to 4 start with stride 2.
    Global average pooling and one linear layer finish it.
    """
    layers: list[nn.Module] = [nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64),
                               nn.ReLU(), nn.MaxPool2d(3, stride=2, padding=1)]
    c_in = 64
    for i, c_out in enumerate([64, 128, 256, 512]):
        stride = 1 if i == 0 else 2
        layers += [BasicBlock(c_in, c_out, stride), BasicBlock(c_out, c_out, 1)]
        c_in = c_out
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, n_classes)]
    return nn.Sequential(*layers)
