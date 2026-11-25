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


INITS: dict[str, Callable[[int, int, np.random.Generator], Array]] = {
    "small N(0, 0.01^2)": lambda m, n, r: r.normal(0.0, 0.01, size=(m, n)),
    "N(0, 1)": lambda m, n, r: r.normal(0.0, 1.0, size=(m, n)),
    "glorot": lambda m, n, r: glorot_normal(m, n, r),
    "he": lambda m, n, r: he_normal(m, n, r),
}


def deep_stats(activation: str, init: str, depth: int = 50, width: int = 256,
               batch: int = 512, seed: int = 0) -> tuple[Array, Array]:
    """Push a random batch through a deep bias-free MLP, backpropagate a random
    upstream gradient, and return per-layer (activation std, gradient std).

    gradient std[l] is the std of dL/dW for layer l (index 0 = first layer).
    """
    rng = np.random.default_rng(seed)
    act, dact = ACTIVATIONS[activation]
    Ws = [INITS[init](width, width, rng) for _ in range(depth)]
    H = rng.normal(size=(batch, width))
    Hs, Zs = [H], []
    for W in Ws:
        Z = H @ W
        H = act(Z)
        Zs.append(Z)
        Hs.append(H)
    G = rng.normal(size=H.shape) / batch          # upstream gradient dL/dH_out
    grad_std = np.zeros(depth)
    for l in range(depth - 1, -1, -1):
        dZ = G * dact(Zs[l])
        grad_std[l] = (Hs[l].T @ dZ).std()
        G = dZ @ Ws[l].T
    act_std = np.array([h.std() for h in Hs[1:]])
    return act_std, grad_std
