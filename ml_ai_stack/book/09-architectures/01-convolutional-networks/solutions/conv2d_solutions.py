"""Reference solutions for the chapter 9.1 exercises.

Exercise 1 (output sizes, by hand). With n = 32:
  (a) k=5, s=1, p=0:  (32 - 5) // 1 + 1 = 28
  (b) k=3, s=1, p=1:  (32 + 2 - 3) // 1 + 1 = 32
  (c) k=3, s=2, p=1:  (32 + 2 - 3) // 2 + 1 = 16   (31 // 2 = 15)
  (d) k=2, s=2, p=0:  (32 - 2) // 2 + 1 = 16
  (e) k=3, s=1, p=0, d=2: span = 2*2 + 1 = 5, (32 - 5) + 1 = 28

Exercise 3 (receptive field). Three 3x3 stride-1 layers: r = 1 + 2 + 2 + 2 = 7, the
same as one 7x7 layer. Parameters for C channels in and out (no bias): 3 * 9C^2 = 27C^2
versus 49C^2, and the stack has two extra non-linearities.
"""
from __future__ import annotations

import numpy as np

from conv2d_scratch import conv2d_im2col, im2col


def same_padding(k: int, dilation: int = 1) -> int:
    """Padding that keeps the size unchanged at stride 1 (odd effective kernel span)."""
    span = dilation * (k - 1) + 1
    if span % 2 == 0:
        raise ValueError("'same' padding needs an odd kernel span")
    return (span - 1) // 2


def sobel_edges(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical Sobel responses of a 2-D image (valid convolution)."""
    gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    w = np.stack([gx, gx.T])[:, None]               # (2 filters, 1 channel, 3, 3)
    out = conv2d_im2col(img[None, None].astype(float), w)
    return out[0, 0], out[0, 1]


def separable_vs_full_params(c_in: int, c_out: int, k: int) -> tuple[int, int]:
    """Weights (no bias) of a full k x k conv versus depthwise k x k plus pointwise 1 x 1."""
    full = c_out * c_in * k * k
    separable = c_in * k * k + c_out * c_in
    return full, separable


def conv2d_weight_grad(x: np.ndarray, grad_out: np.ndarray, w_shape: tuple,
                       stride: int = 1, padding: int = 0) -> np.ndarray:
    """dL/dw for out = conv(x, w), given dL/dout. It is one matrix multiply on im2col columns.

    out[n, o, l] = sum_r W[o, r] * cols[n, r, l], so dL/dW[o, r] = sum_{n,l} g[n, o, l] * cols[n, r, l].
    """
    c_out, c_in, kh, kw = w_shape
    cols = im2col(x, kh, kw, stride, padding)                  # (N, C*kh*kw, L)
    g = grad_out.reshape(grad_out.shape[0], c_out, -1)         # (N, O, L)
    grad = np.einsum("nol,nrl->or", g, cols)
    return grad.reshape(w_shape)
