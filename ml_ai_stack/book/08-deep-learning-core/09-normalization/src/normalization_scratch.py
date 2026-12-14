"""Batch normalization, layer normalization and RMSNorm from scratch in NumPy (chapter 8.9).

Every layer has an explicit forward function that returns (output, cache) and a
backward function that takes the upstream gradient and the cache and returns the
gradients of the input and of the learnable scale (gamma) and shift (beta).
The formulas match torch.nn.BatchNorm1d/2d, LayerNorm and RMSNorm.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

Array = np.ndarray


def _reduce_axes(x: Array) -> tuple[int, ...]:
    """Axes that batch norm averages over: everything except the channel axis 1."""
    if x.ndim < 2:
        raise ValueError("batch norm needs at least 2 dimensions (batch, channels, ...)")
    return tuple(a for a in range(x.ndim) if a != 1)


def _channel_shape(x: Array) -> tuple[int, ...]:
    return tuple(x.shape[1] if a == 1 else 1 for a in range(x.ndim))


def batchnorm_forward(x: Array, gamma: Array, beta: Array, eps: float = 1e-5):
    """Normalize each channel over the batch (and spatial axes), then scale and shift.

    x has shape (N, C) or (N, C, H, W); gamma and beta have shape (C,).
    Returns (out, cache). The variance is the biased one (divide by the count).
    """
    axes, shape = _reduce_axes(x), _channel_shape(x)
    mean = x.mean(axis=axes, keepdims=True)
    var = x.var(axis=axes, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * inv_std
    out = gamma.reshape(shape) * xhat + beta.reshape(shape)
    return out, (xhat, inv_std, gamma, axes, shape)


def batchnorm_backward(dout: Array, cache):
    """Gradients of batch norm. Returns (dx, dgamma, dbeta).

    With dxhat = dout * gamma and m the number of values averaged per channel:
        dx = inv_std / m * (m * dxhat - sum(dxhat) - xhat * sum(dxhat * xhat))
    """
    xhat, inv_std, gamma, axes, shape = cache
    m = xhat.size // xhat.shape[1]
    dgamma = (dout * xhat).sum(axis=axes)
    dbeta = dout.sum(axis=axes)
    dxhat = dout * gamma.reshape(shape)
    dx = inv_std / m * (m * dxhat - dxhat.sum(axis=axes, keepdims=True)
                        - xhat * (dxhat * xhat).sum(axis=axes, keepdims=True))
    return dx, dgamma, dbeta


class BatchNorm:
    """Batch norm with running statistics, for inputs of shape (N, C) or (N, C, H, W).

    Training uses the statistics of the current batch and updates the running
    estimates as r <- (1 - momentum) * r + momentum * batch_stat. As in PyTorch,
    the running variance uses the unbiased batch variance (divide by m - 1)
    while the normalization itself uses the biased one (divide by m).
    """

    def __init__(self, channels: int, eps: float = 1e-5, momentum: float = 0.1):
        self.gamma = np.ones(channels)
        self.beta = np.zeros(channels)
        self.running_mean = np.zeros(channels)
        self.running_var = np.ones(channels)
        self.eps, self.momentum = eps, momentum
        self.training = True
        self._cache = None

    def forward(self, x: Array) -> Array:
        if self.training:
            out, self._cache = batchnorm_forward(x, self.gamma, self.beta, self.eps)
            axes = _reduce_axes(x)
            m = x.size // x.shape[1]
            if m < 2:
                raise ValueError("batch norm needs more than one value per channel in training mode")
            mean, var = x.mean(axis=axes), x.var(axis=axes) * m / (m - 1)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            return out
        shape = _channel_shape(x)
        xhat = (x - self.running_mean.reshape(shape)) / np.sqrt(self.running_var.reshape(shape) + self.eps)
        return self.gamma.reshape(shape) * xhat + self.beta.reshape(shape)

    def backward(self, dout: Array):
        if self._cache is None:
            raise RuntimeError("call forward in training mode before backward")
        return batchnorm_backward(dout, self._cache)


def layernorm_forward(x: Array, gamma: Array, beta: Array, eps: float = 1e-5):
    """Normalize each example over its last axis, then scale and shift.

    x has shape (..., D); gamma and beta have shape (D,). Biased variance.
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * inv_std
    return gamma * xhat + beta, (xhat, inv_std, gamma)


def layernorm_backward(dout: Array, cache):
    """Gradients of layer norm. Returns (dx, dgamma, dbeta).

    Same algebra as batch norm, with the sums running over the feature axis:
        dx = inv_std / D * (D * dxhat - sum(dxhat) - xhat * sum(dxhat * xhat))
    """
    xhat, inv_std, gamma = cache
    d = xhat.shape[-1]
    lead = tuple(range(xhat.ndim - 1))
    dgamma = (dout * xhat).sum(axis=lead)
    dbeta = dout.sum(axis=lead)
    dxhat = dout * gamma
    dx = inv_std / d * (d * dxhat - dxhat.sum(axis=-1, keepdims=True)
                        - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True))
    return dx, dgamma, dbeta


def rmsnorm_forward(x: Array, gamma: Array, eps: float = 1e-6):
    """RMSNorm: divide by the root mean square over the last axis, no centering, no shift."""
    inv_rms = 1.0 / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps)
    xhat = x * inv_rms
    return gamma * xhat, (xhat, inv_rms, gamma)


def rmsnorm_backward(dout: Array, cache):
    """Gradients of RMSNorm. Returns (dx, dgamma)."""
    xhat, inv_rms, gamma = cache
    d = xhat.shape[-1]
    lead = tuple(range(xhat.ndim - 1))
    dgamma = (dout * xhat).sum(axis=lead)
    dxhat = dout * gamma
    dx = inv_rms * (dxhat - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True) / d)
    return dx, dgamma


def numerical_grad(f: Callable[[Array], float], x: Array, h: float = 1e-6) -> Array:
    """Central finite-difference gradient of a scalar function f at x."""
    grad = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + h
        plus = f(x)
        x[i] = old - h
        minus = f(x)
        x[i] = old
        grad[i] = (plus - minus) / (2 * h)
    return grad


def max_rel_error(a: Array, b: Array) -> float:
    """max |a - b| / max(1e-8, |a| + |b|), the usual gradient-check score."""
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))
