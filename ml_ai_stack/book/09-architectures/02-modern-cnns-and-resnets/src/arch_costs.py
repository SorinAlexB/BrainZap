"""Costs of whole networks (chapter 9.2): parameters, multiply-accumulates, activation memory and latency
for VGG-style, ResNet-18 and MobileNet-style networks, and how much memory backpropagation keeps."""
from __future__ import annotations

import time
from collections import OrderedDict

import torch
from torch import nn


# ---------------------------------------------------------------- the three families

def vgg11(n_classes: int = 1000) -> nn.Sequential:
    """VGG-11 (configuration A of Simonyan and Zisserman 2015): 8 conv layers, 5 max-pools, 3 FC layers."""
    cfg = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
    layers: list[nn.Module] = []
    c = 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU()]
            c = v
    layers += [nn.Flatten(), nn.Linear(512 * 7 * 7, 4096), nn.ReLU(), nn.Dropout(), nn.Linear(4096, 4096), nn.ReLU(),
               nn.Dropout(), nn.Linear(4096, n_classes)]
    return nn.Sequential(*layers)


def mobilenet_v1(n_classes: int = 1000) -> nn.Sequential:
    """MobileNet v1 (Howard et al. 2017), width multiplier 1: a stem conv, then 13 depthwise-separable blocks."""
    def dw(c_in: int, c_out: int, stride: int) -> list[nn.Module]:
        return [nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False), nn.BatchNorm2d(c_in), nn.ReLU(),
                nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]
    layers: list[nn.Module] = [nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU()]
    spec = [(32, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 512, 2)] \
        + [(512, 512, 1)] * 5 + [(512, 1024, 2), (1024, 1024, 1)]
    for a, b, s in spec:
        layers += dw(a, b, s)
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1024, n_classes)]
    return nn.Sequential(*layers)


# ---------------------------------------------------------------- counting

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, input_shape: tuple[int, ...]) -> int:
    """Multiply-accumulates of all convolution and linear layers for one forward pass (a hook on each)."""
    total = 0

    def conv_hook(m, inp, out):
        nonlocal total
        total += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def linear_hook(m, inp, out):
        nonlocal total
        total += m.in_features * m.out_features

    handles = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    handles += [m.register_forward_hook(linear_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    for h in handles:
        h.remove()
    return total


def latency_ms(model: nn.Module, input_shape: tuple[int, ...], batch: int = 1, repeats: int = 5) -> float:
    """Median wall-clock milliseconds of a forward pass on this machine (one warm-up call first)."""
    model.eval()
    x = torch.zeros(batch, *input_shape)
    times = []
    with torch.no_grad():
        model(x)
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)
    return sorted(times)[len(times) // 2]


# ---------------------------------------------------------------- memory

def saved_activation_bytes(model: nn.Module, x: torch.Tensor, train: bool = True) -> int:
    """Bytes of the distinct non-parameter tensors that autograd saves for backward during one forward pass.

    Uses torch.autograd.graph.saved_tensors_hooks: every tensor packed for backward is seen once; tensors that
    share storage (a ReLU output that is also the next layer's input) are counted once, and parameters are skipped.
    """
    seen: "OrderedDict[int, int]" = OrderedDict()
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}

    def pack(t: torch.Tensor):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in param_ptrs:
            seen[ptr] = max(seen.get(ptr, 0), t.untyped_storage().nbytes())
        return t

    model.train(train)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(x)
    return sum(seen.values())


def peak_inference_bytes(model: nn.Module, x: torch.Tensor) -> int:
    """Largest (input + output) pair of activations among the top-level layers of a Sequential: what an
    inference pass must hold at once, since every earlier activation can be freed."""
    model.eval()
    peak, h = 0, x
    with torch.no_grad():
        for layer in model:
            out = layer(h)
            peak = max(peak, (h.numel() + out.numel()) * h.element_size())
            h = out
    return peak


def training_memory_bytes(model: nn.Module, x: torch.Tensor, optimizer_states: int = 2) -> dict[str, int]:
    """Parameters, gradients, optimizer state (2 numbers per parameter for Adam) and saved activations."""
    p = count_params(model) * 4
    return {"parameters": p, "gradients": p, "optimizer": optimizer_states * p,
            "saved activations": saved_activation_bytes(model, x, train=True)}
