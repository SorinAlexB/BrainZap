"""Solutions to the exercises of chapter 10.8."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from image_processing import correlate2d, gaussian_blur, sobel  # noqa: E402


def equalize_by_hand() -> np.ndarray:
    """Counts: level 0 -> 2, 1 -> 3, 3 -> 1. cdf: 0 -> 2, 1 -> 5, 2 -> 5, 3 -> 6. N = 6, cdf_min = 2.
    0 -> round(255 * 0 / 4) = 0; 1 -> round(255 * 3 / 4) = 191; 3 -> round(255 * 4 / 4) = 255."""
    return np.array([[0, 0, 191], [191, 191, 255]], dtype=np.uint8)


LAPLACE = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def laplacian(img: np.ndarray) -> np.ndarray:
    """Second-derivative filter. On the white square it is negative just inside the edge (a bright pixel next
    to dark ones), positive just outside, and zero in flat regions and on straight ramps. Edges are its
    zero crossings. Because it differentiates twice and has no smoothing across, it amplifies pixel noise more
    than Sobel, which is why it is used as the Laplacian of a Gaussian (blur first)."""
    return correlate2d(img, LAPLACE)


def blur_preserves_sum(img: np.ndarray, sigma: float) -> float:
    """A normalised kernel (weights summing to 1) moves brightness around without creating or removing it, so
    the total is preserved except where the kernel hangs over the border. An unnormalised kernel would scale
    the image's brightness by its sum."""
    pad = 6 * int(np.ceil(sigma))
    big = np.pad(img.astype(np.float64), pad)
    out = gaussian_blur(big, sigma)
    return float(abs(out.sum() - big.sum()) / big.sum())


def downsample(img: np.ndarray, factor: int, sigma: float = 0.0) -> np.ndarray:
    """Keep every `factor`-th pixel, after an optional Gaussian blur.

    A checkerboard of 2-pixel squares repeats every 4 pixels: a frequency of 1/4 cycle per pixel. Keeping
    every 4th pixel samples at 1/4 per pixel, far below twice that frequency, so the pattern aliases into a
    constant or a coarse false pattern (here all samples land on the same colour, so the result is flat but
    at a wrong brightness of 0 or 1 instead of the true average 0.5). Blurring first removes the frequencies
    the new grid cannot represent, and the result is close to the correct grey of 0.5.
    """
    src = gaussian_blur(img, sigma) if sigma > 0 else img
    return src[::factor, ::factor]


def shi_tomasi(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """min eigenvalue of M = [[a, b], [b, c]]: (a + c)/2 - sqrt(((a - c)/2)^2 + b^2)."""
    gx, gy = sobel(img)
    a, b, c = gaussian_blur(gx * gx, sigma), gaussian_blur(gx * gy, sigma), gaussian_blur(gy * gy, sigma)
    return (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b ** 2)
