"""Activation functions, their derivatives, and weight initialisers (chapter 8.7)."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.special import erf

Array = np.ndarray


# --- activations and derivatives ------------------------------------------------

def sigmoid(z: Array) -> Array:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


def d_sigmoid(z: Array) -> Array:
    s = sigmoid(z)
    return s * (1 - s)


def d_tanh(z: Array) -> Array:
    return 1.0 - np.tanh(z) ** 2


def relu(z: Array) -> Array:
    return np.maximum(0.0, z)


def d_relu(z: Array) -> Array:
    """1 for z > 0, else 0 (the value at exactly 0 is a convention; PyTorch uses 0)."""
    return (np.asarray(z) > 0).astype(float)


def leaky_relu(z: Array, a: float = 0.01) -> Array:
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, z, a * z)


def d_leaky_relu(z: Array, a: float = 0.01) -> Array:
    return np.where(np.asarray(z) > 0, 1.0, a)


def elu(z: Array, alpha: float = 1.0) -> Array:
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, z, alpha * np.expm1(np.minimum(z, 0)))


def d_elu(z: Array, alpha: float = 1.0) -> Array:
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, 1.0, alpha * np.exp(np.minimum(z, 0)))


def gelu(z: Array) -> Array:
    """Exact GELU: z * Phi(z), Phi the standard normal CDF."""
    z = np.asarray(z, dtype=float)
    return 0.5 * z * (1.0 + erf(z / math.sqrt(2)))


def d_gelu(z: Array) -> Array:
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + erf(z / math.sqrt(2))) + z * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)


def gelu_tanh(z: Array) -> Array:
    """The tanh approximation of GELU used in GPT-2 and BERT code."""
    z = np.asarray(z, dtype=float)
    return 0.5 * z * (1.0 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3)))


def silu(z: Array) -> Array:
    """SiLU / Swish: z * sigmoid(z)."""
    return np.asarray(z, dtype=float) * sigmoid(z)


def d_silu(z: Array) -> Array:
    s = sigmoid(z)
    return s * (1 + np.asarray(z) * (1 - s))


ACTIVATIONS: dict[str, tuple[Callable[[Array], Array], Callable[[Array], Array]]] = {
    "linear": (lambda z: np.asarray(z, dtype=float), lambda z: np.ones_like(np.asarray(z, dtype=float))),
    "sigmoid": (sigmoid, d_sigmoid),
    "tanh": (np.tanh, d_tanh),
    "relu": (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu),
    "elu": (elu, d_elu),
    "gelu": (gelu, d_gelu),
    "silu": (silu, d_silu),
}


# --- initialisation ---------------------------------------------------------------

def calculate_gain(nonlinearity: str, param: float | None = None) -> float:
    """The gains PyTorch's torch.nn.init.calculate_gain uses."""
    if nonlinearity in ("linear", "sigmoid", "conv1d", "conv2d", "conv3d"):
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        a = 0.01 if param is None else param
        return math.sqrt(2.0 / (1 + a ** 2))
    if nonlinearity == "selu":
        return 3.0 / 4.0
    raise ValueError(f"unknown nonlinearity {nonlinearity!r}")


def glorot_uniform(fan_in: int, fan_out: int, rng: np.random.Generator, gain: float = 1.0) -> Array:
    """U(-a, a) with a = gain * sqrt(6 / (fan_in + fan_out)); shape (fan_in, fan_out)."""
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-a, a, size=(fan_in, fan_out))


def glorot_normal(fan_in: int, fan_out: int, rng: np.random.Generator, gain: float = 1.0) -> Array:
    """N(0, gain^2 * 2 / (fan_in + fan_out))."""
    return rng.normal(0.0, gain * math.sqrt(2.0 / (fan_in + fan_out)), size=(fan_in, fan_out))


def he_normal(fan_in: int, fan_out: int, rng: np.random.Generator, gain: float = math.sqrt(2.0)) -> Array:
    """N(0, gain^2 / fan_in); the default gain sqrt(2) is He et al.'s choice for ReLU."""
    return rng.normal(0.0, gain / math.sqrt(fan_in), size=(fan_in, fan_out))


def he_uniform(fan_in: int, fan_out: int, rng: np.random.Generator, gain: float = math.sqrt(2.0)) -> Array:
    """U(-a, a) with a = gain * sqrt(3 / fan_in)."""
    a = gain * math.sqrt(3.0 / fan_in)
    return rng.uniform(-a, a, size=(fan_in, fan_out))


def lecun_normal(fan_in: int, fan_out: int, rng: np.random.Generator) -> Array:
    """N(0, 1 / fan_in)."""
    return he_normal(fan_in, fan_out, rng, gain=1.0)


def torch_default_linear_bound(fan_in: int) -> float:
    """nn.Linear's default weight init is U(-b, b) with b = 1/sqrt(fan_in).

    It is kaiming_uniform_ with a = sqrt(5): gain sqrt(2 / (1 + 5)) = sqrt(1/3),
    bound gain * sqrt(3 / fan_in) = 1 / sqrt(fan_in).
    """
    return 1.0 / math.sqrt(fan_in)


def signal_propagation(activation: str, weight_std: float, depth: int = 50, width: int = 256,
                       batch: int = 512, seed: int = 0) -> tuple[Array, Array]:
    """Push a standard-normal batch through a deep bias-free MLP with N(0, weight_std^2)
    weights, then backpropagate a standard-normal upstream gradient.

    Returns (rms of the activations h_l, rms of the gradients dL/dh_{l-1}), one value
    per layer l = 1..depth. rms(a) = sqrt(mean(a^2)), the quantity the variance
    derivation tracks. grad_rms[0] is the gradient that reaches the input.
    """
    rng = np.random.default_rng(seed)
    act, dact = ACTIVATIONS[activation]
    Ws = [rng.normal(0.0, weight_std, size=(width, width)) for _ in range(depth)]
    H = rng.normal(size=(batch, width))
    Zs, act_rms = [], np.zeros(depth)
    for l, W in enumerate(Ws):
        Z = H @ W
        H = act(Z)
        Zs.append(Z)
        act_rms[l] = np.sqrt(np.mean(H ** 2))
    G = rng.normal(size=H.shape)                      # upstream gradient dL/dh_depth
    grad_rms = np.zeros(depth)
    for l in range(depth - 1, -1, -1):
        G = (G * dact(Zs[l])) @ Ws[l].T               # dL/dh_{l-1}
        grad_rms[l] = np.sqrt(np.mean(G ** 2))
    return act_rms, grad_rms


def second_moment_gain(activation: str, n_samples: int = 1_000_000, seed: int = 0) -> tuple[float, float]:
    """Monte Carlo E[phi(z)^2] and E[phi'(z)^2] for z ~ N(0, 1)."""
    act, dact = ACTIVATIONS[activation]
    z = np.random.default_rng(seed).normal(size=n_samples)
    return float(np.mean(act(z) ** 2)), float(np.mean(dact(z) ** 2))


def dead_fraction(H: Array) -> float:
    """Fraction of units (columns) that output exactly 0 for every row of the batch."""
    return float(np.mean(np.all(np.asarray(H) == 0, axis=0)))


# --- a deep network in PyTorch ------------------------------------------------------

def deep_relu_mlp(depth: int, width: int, init: str, n_in: int = 64, n_out: int = 10, seed: int = 0):
    """`depth` hidden Linear+ReLU layers, then a Linear output layer.

    init: "small" (N(0, 0.01^2)), "default" (PyTorch's nn.Linear init, left as is),
    "xavier" (Glorot normal) or "he" (Kaiming normal, fan_in, ReLU gain).
    Biases are zero except for "default", which keeps PyTorch's own bias init.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    sizes = [n_in] + [width] * depth + [n_out]
    layers: list = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        lin = nn.Linear(m, n)
        if init != "default":
            if init == "small":
                nn.init.normal_(lin.weight, 0.0, 0.01)
            elif init == "xavier":
                nn.init.xavier_normal_(lin.weight)
            elif init == "he":
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            else:
                raise ValueError(f"unknown init {init!r}")
            nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def digits_standardized(seed: int = 0):
    """Digits, stratified 75/25 split, features standardized with training statistics.
    Returns float32 / int64 tensors X_tr, X_te, y_tr, y_te."""
    import torch
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    f = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    return f(X_tr), f(X_te), torch.tensor(y_tr), torch.tensor(y_te)


def train_sgd(model, X, y, epochs: int = 15, lr: float = 0.01, momentum: float = 0.9,
              batch_size: int = 64, seed: int = 0) -> list[float]:
    """Mini-batch SGD with cross-entropy; returns the full-training-set loss after each epoch."""
    import torch
    import torch.nn.functional as F

    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    g = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            F.cross_entropy(model(X[idx]), y[idx]).backward()
            opt.step()
        with torch.no_grad():
            history.append(F.cross_entropy(model(X), y).item())
    return history


# --- the rest of the activation zoo (SELU, PReLU, RReLU, Mish) ----------------------

SELU_ALPHA = 1.6732632423543772
SELU_LAMBDA = 1.0507009873554805


def selu(z: Array) -> Array:
    """Scaled ELU: lambda * z for z > 0, lambda * alpha * (e^z - 1) otherwise."""
    return SELU_LAMBDA * elu(z, SELU_ALPHA)


def d_selu(z: Array) -> Array:
    return SELU_LAMBDA * d_elu(z, SELU_ALPHA)


def prelu(z: Array, a: float | Array) -> Array:
    """Parametric ReLU: z for z > 0, a * z otherwise, with the slope a learned."""
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, z, a * z)


def d_prelu_slope(z: Array) -> Array:
    """d prelu / d a = z for z <= 0 and 0 for z > 0."""
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, 0.0, z)


def rrelu(z: Array, rng: np.random.Generator | None = None, lower: float = 1 / 8, upper: float = 1 / 3) -> Array:
    """Randomized leaky ReLU. Training (rng given): each negative input gets its own
    slope drawn from U(lower, upper). Evaluation (rng None): the mean slope."""
    z = np.asarray(z, dtype=float)
    a = (lower + upper) / 2 if rng is None else rng.uniform(lower, upper, size=z.shape)
    return np.where(z >= 0, z, a * z)


def softplus(z: Array) -> Array:
    return np.logaddexp(0.0, np.asarray(z, dtype=float))


def mish(z: Array) -> Array:
    """Mish: z * tanh(softplus(z))."""
    z = np.asarray(z, dtype=float)
    return z * np.tanh(softplus(z))


def d_mish(z: Array) -> Array:
    z = np.asarray(z, dtype=float)
    t = np.tanh(softplus(z))
    return t + z * (1 - t ** 2) * sigmoid(z)


ACTIVATIONS["selu"] = (selu, d_selu)
ACTIVATIONS["mish"] = (mish, d_mish)


def layer_moments(activation: str, weight_std_fn, depth: int = 50, width: int = 256, batch: int = 512,
                  seed: int = 0) -> tuple[Array, Array]:
    """Push a standard-normal batch through `depth` bias-free layers with N(0, weight_std^2)
    weights, where weight_std = weight_std_fn(width). Return the mean and the variance
    of the activations after each layer (over every unit and example)."""
    rng = np.random.default_rng(seed)
    act, _ = ACTIVATIONS[activation]
    s = weight_std_fn(width)
    H = rng.normal(size=(batch, width))
    means, variances = np.zeros(depth), np.zeros(depth)
    for l in range(depth):
        H = act(H @ rng.normal(0.0, s, size=(width, width)))
        means[l], variances[l] = H.mean(), H.var()
    return means, variances


def alpha_dropout(h: Array, p: float, rng: np.random.Generator) -> Array:
    """Dropout that keeps SELU's mean 0 / variance 1: dropped units are set to the
    SELU saturation value alpha' = -lambda * alpha, then an affine map restores the moments."""
    if p == 0.0:
        return np.asarray(h, dtype=float)
    alpha_p = -SELU_LAMBDA * SELU_ALPHA
    keep = rng.random(np.shape(h)) >= p
    q = 1.0 - p
    a = (q + alpha_p ** 2 * q * p) ** -0.5
    b = -a * p * alpha_p
    return a * np.where(keep, h, alpha_p) + b
