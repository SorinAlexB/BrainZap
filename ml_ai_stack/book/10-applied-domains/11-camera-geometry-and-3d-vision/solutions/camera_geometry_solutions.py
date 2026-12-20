"""Solutions to the exercises of chapter 10.11."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from camera_geometry import render_ray  # noqa: E402


def focal_from_fov(width_px: int, fov_deg: float) -> float:
    """Half the image width subtends half the field of view: tan(fov / 2) = (width / 2) / f."""
    return (width_px / 2) / np.tan(np.deg2rad(fov_deg) / 2)


def ransac_rounds(inlier_fraction: float, sample_size: int, success: float = 0.99) -> int:
    """A sample is all inliers with probability w^s; N rounds all fail with probability (1 - w^s)^N.
    Setting that to 1 - p gives N = log(1 - p) / log(1 - w^s). A fundamental matrix (s = 8) needs far more
    rounds than a homography (s = 4) at the same inlier fraction."""
    return int(np.ceil(np.log(1 - success) / np.log(1 - inlier_fraction ** sample_size)))


def essential_from_fundamental(F: np.ndarray, K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    """E = K2^T F K1, scaled so its largest singular value is 1. A valid essential matrix has two equal
    singular values and one zero, because E = [t]_x R and [t]_x has singular values |t|, |t|, 0."""
    E = K2.T @ F @ K1
    return E / np.linalg.svd(E, compute_uv=False)[0]


def depth_error(Z: float, f: float, B: float, disparity_error: float = 1.0) -> float:
    """Z = f B / d, so dZ/dd = -f B / d^2 = -Z^2 / (f B): the error grows with the square of the distance."""
    return Z ** 2 / (f * B) * disparity_error


def homography_from_rotation(K: np.ndarray, R: np.ndarray) -> np.ndarray:
    """A camera that only rotates sees x' ~ K R K^-1 x, whatever the depth of each point, because without
    translation there is no parallax. This is why panoramas are stitched with homographies."""
    H = K @ R @ np.linalg.inv(K)
    return H / H[2, 2]


def expected_depth(sigmas: np.ndarray, depths: np.ndarray, deltas: np.ndarray) -> float:
    """Composite depths instead of colours with NeRF's weights: sum w_i z_i."""
    _, w, _ = render_ray(sigmas, depths[:, None], deltas)
    return float((w * depths).sum())
