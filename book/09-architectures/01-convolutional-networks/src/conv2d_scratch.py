"""2-D convolution from scratch: nested loops, then im2col, plus pooling and receptive fields.

Shapes follow PyTorch: inputs are (N, C, H, W) = (batch, channels, height, width),
weights are (O, C, kH, kW) = (output channels, input channels, kernel height, kernel width).
Like PyTorch (and every deep learning library), "convolution" here means
cross-correlation: the kernel is not flipped.
"""
from __future__ import annotations

import numpy as np


def conv_output_size(n: int, k: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """Output length along one axis: floor((n + 2p - d(k - 1) - 1) / s) + 1."""
    span = dilation * (k - 1) + 1  # how many input positions one kernel covers
    if n + 2 * padding < span:
        raise ValueError("kernel is larger than the padded input")
    return (n + 2 * padding - span) // stride + 1


def conv2d_loops(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None,
                 stride: int = 1, padding: int = 0, dilation: int = 1) -> np.ndarray:
    """Direct definition of a 2-D convolution layer with seven nested loops. Slow; for checking."""
    n_batch, c_in, h, wd = x.shape
    c_out, c_in_w, kh, kw = w.shape
    if c_in != c_in_w:
        raise ValueError(f"input has {c_in} channels but weights expect {c_in_w}")
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    h_out = conv_output_size(h, kh, stride, padding, dilation)
    w_out = conv_output_size(wd, kw, stride, padding, dilation)
    out = np.zeros((n_batch, c_out, h_out, w_out), dtype=np.result_type(x, w))
    for n in range(n_batch):
        for o in range(c_out):
            for i in range(h_out):
                for j in range(w_out):
                    total = 0.0
                    for c in range(c_in):
                        for u in range(kh):
                            for v in range(kw):
                                total += w[o, c, u, v] * xp[n, c, i * stride + u * dilation,
                                                            j * stride + v * dilation]
                    out[n, o, i, j] = total + (b[o] if b is not None else 0.0)
    return out


def im2col(x: np.ndarray, kh: int, kw: int, stride: int = 1, padding: int = 0,
           dilation: int = 1) -> np.ndarray:
    """Unfold every kernel-sized patch into a column.

    Returns an array of shape (N, C * kh * kw, L) where L = h_out * w_out is the
    number of output positions. Row order is (c, u, v), matching w.reshape(O, -1).
    Same layout as torch.nn.functional.unfold.
    """
    n_batch, c_in, h, wd = x.shape
    h_out = conv_output_size(h, kh, stride, padding, dilation)
    w_out = conv_output_size(wd, kw, stride, padding, dilation)
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    cols = np.empty((n_batch, c_in, kh, kw, h_out, w_out), dtype=x.dtype)
    for u in range(kh):
        for v in range(kw):
            r0, c0 = u * dilation, v * dilation
            # All output positions at once for this kernel offset (u, v).
            cols[:, :, u, v] = xp[:, :, r0:r0 + stride * h_out:stride, c0:c0 + stride * w_out:stride]
    return cols.reshape(n_batch, c_in * kh * kw, h_out * w_out)


def conv2d_im2col(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None,
                  stride: int = 1, padding: int = 0, dilation: int = 1) -> np.ndarray:
    """Convolution as one matrix multiply: (O, C*kh*kw) @ (N, C*kh*kw, L) -> (N, O, L)."""
    c_out, _, kh, kw = w.shape
    h_out = conv_output_size(x.shape[2], kh, stride, padding, dilation)
    w_out = conv_output_size(x.shape[3], kw, stride, padding, dilation)
    cols = im2col(x, kh, kw, stride, padding, dilation)
    out = w.reshape(c_out, -1) @ cols                     # broadcasts over the batch
    if b is not None:
        out = out + b[None, :, None]
    return out.reshape(x.shape[0], c_out, h_out, w_out)


def max_pool2d(x: np.ndarray, k: int, stride: int | None = None) -> np.ndarray:
    """Max over each k x k window (no padding). Default stride = k, like PyTorch."""
    stride = k if stride is None else stride
    n_batch, c_in, h, wd = x.shape
    h_out = conv_output_size(h, k, stride)
    w_out = conv_output_size(wd, k, stride)
    # Treat channels as separate images so each window holds one channel's values.
    cols = im2col(x.reshape(n_batch * c_in, 1, h, wd), k, k, stride)
    return cols.max(axis=1).reshape(n_batch, c_in, h_out, w_out)


def receptive_field(layers: list[tuple[int, int]]) -> tuple[int, int]:
    """Receptive field size and jump after a stack of (kernel, stride) layers.

    r_out = r_in + (k - 1) * j_in and j_out = j_in * s, starting from r = j = 1.
    The jump j is the distance in input pixels between neighbouring outputs.
    """
    r, j = 1, 1
    for k, s in layers:
        r += (k - 1) * j
        j *= s
    return r, j


def conv_params(c_in: int, c_out: int, k: int, bias: bool = True) -> int:
    """Number of learnable numbers in a k x k convolution layer."""
    return c_out * c_in * k * k + (c_out if bias else 0)
