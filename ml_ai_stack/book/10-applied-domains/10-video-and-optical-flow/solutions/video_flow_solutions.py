"""Solutions to the exercises of chapter 10.10."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from video_flow import pyramid_lk  # noqa: E402


def normal_flow(Ix: float, Iy: float, It: float) -> tuple[float, float]:
    """The constraint 2u + 0v - 1 = 0 fixes u = 0.5 and says nothing about v, because the brightness does not
    change in y: any motion along y leaves the pixel's value unchanged. The normal flow is the smallest flow
    that satisfies the constraint: -It * grad I / |grad I|^2 = (0.5, 0)."""
    g2 = Ix ** 2 + Iy ** 2
    return -It * Ix / g2, -It * Iy / g2


def storage_tb(cameras: int, days: int, h: int, w: int, fps: int, compression: float) -> float:
    """cameras * seconds * bytes per frame * fps / compression, in terabytes (1e12 bytes).
    200 cameras, 30 days, 720p RGB, 15 fps, 100x: about 215 TB."""
    seconds = days * 86400
    return cameras * seconds * h * w * 3 * fps / compression / 1e12


def lk_window(Ix: np.ndarray, Iy: np.ndarray, It: np.ndarray, min_eig: float = 1e-8):
    A = np.array([[np.sum(Ix * Ix), np.sum(Ix * Iy)], [np.sum(Ix * Iy), np.sum(Iy * Iy)]])
    b = -np.array([np.sum(Ix * It), np.sum(Iy * It)])
    if np.linalg.eigvalsh(A)[0] < min_eig:
        return None
    u, v = np.linalg.solve(A, b)
    return float(u), float(v)


def frame_difference_clips(x: torch.Tensor) -> torch.Tensor:
    """(B, C, T, H, W) -> (B, C, T-1, H, W) of F_{t+1} - F_t.

    Each difference frame on its own shows where the digit arrived (positive) and where it left (negative),
    so the direction is visible in a single frame. Averaging over time no longer destroys the signal:
    the temporal information has been moved into the input.
    """
    return x[:, :, 1:] - x[:, :, :-1]


def forward_backward_error(f0: np.ndarray, f1: np.ndarray, levels: int = 3) -> np.ndarray:
    """Per-pixel |w_f(p) + w_b(p + w_f(p))|. Where a point is visible in both frames, the round trip returns
    it home and the error is near zero. Where it is occluded in one frame, the two flows describe different
    surfaces and do not cancel. Pipelines mark pixels with a large round-trip error as unreliable or occluded."""
    uf, vf = pyramid_lk(f0, f1, levels)
    ub, vb = pyramid_lk(f1, f0, levels)
    H, W = f0.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    ub_at = ndi.map_coordinates(ub, [yy + vf, xx + uf], order=1, mode="nearest")
    vb_at = ndi.map_coordinates(vb, [yy + vf, xx + uf], order=1, mode="nearest")
    return np.hypot(uf + ub_at, vf + vb_at)
