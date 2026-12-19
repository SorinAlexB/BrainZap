"""Video from scratch: motion detection, optical flow (Lucas-Kanade, Horn-Schunck, coarse to fine) and video
classifiers that do and do not see time. Chapter 10.10."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from scipy import ndimage as ndi
from sklearn.datasets import load_digits


# ---------------------------------------------------------------- synthetic scenes
def smooth_texture(n: int = 64, seed: int = 0, sigma: float = 2.0) -> np.ndarray:
    """A random smooth image in [0, 1]: blurred noise has gradients in every direction, good for flow."""
    rng = np.random.default_rng(seed)
    img = ndi.gaussian_filter(rng.random((n, n)), sigma)
    return (img - img.min()) / (img.max() - img.min())


def warp_by_flow(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Next frame I1 with I1(x + u, y + v) = I0(x, y), via backward sampling I1(p) = I0(p - flow) with cubic splines."""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    return ndi.map_coordinates(img, [yy - v, xx - u], order=3, mode="nearest")


def rotation_flow(n: int, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """Flow field of a small rotation about the image centre: (u, v) = R p - p."""
    t = np.deg2rad(degrees)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    c = (n - 1) / 2
    x, y = xx - c, yy - c
    return (np.cos(t) * x - np.sin(t) * y) - x, (np.sin(t) * x + np.cos(t) * y) - y


# ---------------------------------------------------------------- motion detection
def frame_difference(f0: np.ndarray, f1: np.ndarray, thresh: float) -> np.ndarray:
    return np.abs(f1.astype(np.float64) - f0) > thresh


def running_background(frames: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average background B_t = (1 - alpha) B_{t-1} + alpha F_t; returns B after every frame."""
    B = frames[0].astype(np.float64).copy()
    out = []
    for f in frames:
        B = (1 - alpha) * B + alpha * f
        out.append(B.copy())
    return np.stack(out)


# ---------------------------------------------------------------- optical flow
def image_derivatives(f0: np.ndarray, f1: np.ndarray):
    """Spatial derivatives of the average frame (central differences) and the temporal difference."""
    avg = 0.5 * (f0 + f1)
    Iy, Ix = np.gradient(avg)
    It = f1 - f0
    return Ix, Iy, It


def lucas_kanade(f0: np.ndarray, f1: np.ndarray, sigma: float = 2.0, eps: float = 1e-6):
    """Dense Lucas-Kanade: in a Gaussian window around each pixel, solve the 2 x 2 least-squares system
    [sum Ix^2, sum IxIy; sum IxIy, sum Iy^2] [u; v] = -[sum IxIt; sum IyIt].
    Returns u, v and the smaller eigenvalue of the matrix (small: the aperture problem, flow unreliable)."""
    Ix, Iy, It = image_derivatives(f0, f1)
    g = lambda a: ndi.gaussian_filter(a, sigma)
    a, b, c = g(Ix * Ix), g(Ix * Iy), g(Iy * Iy)
    p, q = -g(Ix * It), -g(Iy * It)
    det = a * c - b * b
    u = (c * p - b * q) / (det + eps)
    v = (a * q - b * p) / (det + eps)
    lam_min = (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    return u, v, lam_min


def horn_schunck(f0: np.ndarray, f1: np.ndarray, alpha: float = 1.0, iters: int = 200):
    """Horn-Schunck: minimise sum (Ix u + Iy v + It)^2 + alpha^2 (|grad u|^2 + |grad v|^2) by Jacobi iterations
    u = u_avg - Ix (Ix u_avg + Iy v_avg + It) / (alpha^2 + Ix^2 + Iy^2), and the same for v."""
    Ix, Iy, It = image_derivatives(f0, f1)
    kernel = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]]) / 12.0
    u = np.zeros_like(f0)
    v = np.zeros_like(f0)
    for _ in range(iters):
        ua = ndi.convolve(u, kernel, mode="nearest")
        va = ndi.convolve(v, kernel, mode="nearest")
        common = (Ix * ua + Iy * va + It) / (alpha ** 2 + Ix ** 2 + Iy ** 2)
        u, v = ua - Ix * common, va - Iy * common
    return u, v


def pyramid_lk(f0: np.ndarray, f1: np.ndarray, levels: int = 3, sigma: float = 2.0, iters: int = 3):
    """Coarse to fine: estimate flow on downsampled images, upsample it (doubling its values), warp the second
    frame back by the current estimate, and estimate only the remaining small motion at the next level."""
    pyr0, pyr1 = [f0], [f1]
    for _ in range(levels - 1):
        pyr0.append(ndi.zoom(ndi.gaussian_filter(pyr0[-1], 1.0), 0.5, order=1))
        pyr1.append(ndi.zoom(ndi.gaussian_filter(pyr1[-1], 1.0), 0.5, order=1))
    u = np.zeros_like(pyr0[-1])
    v = np.zeros_like(pyr0[-1])
    for lvl in range(levels - 1, -1, -1):
        a, b = pyr0[lvl], pyr1[lvl]
        if u.shape != a.shape:
            u = 2 * ndi.zoom(u, np.array(a.shape) / np.array(u.shape), order=1)
            v = 2 * ndi.zoom(v, np.array(a.shape) / np.array(v.shape), order=1)
        for _ in range(iters):
            H, W = a.shape
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
            b_back = ndi.map_coordinates(b, [yy + v, xx + u], order=3, mode="nearest")
            du, dv, _ = lucas_kanade(a, b_back, sigma)
            u, v = u + du, v + dv
    return u, v


def endpoint_error(u, v, u_true, v_true, border: int = 6) -> float:
    """Mean Euclidean distance between estimated and true flow vectors, ignoring a border."""
    s = (slice(border, -border), slice(border, -border))
    return float(np.mean(np.hypot(u[s] - u_true[s], v[s] - v_true[s])))


# ---------------------------------------------------------------- learning from video
DIRECTIONS = {0: (0, 1), 1: (0, -1), 2: (1, 0), 3: (-1, 0)}  # (dy, dx): right, left, down, up


def moving_digit_clips(n: int, seed: int, frames: int = 6, size: int = 16):
    """Clips of one digit moving one pixel per frame in one of four directions. Returns
    clips (n, 1, T, H, W), the direction labels (the motion) and the digit labels (the appearance)."""
    X, y = load_digits(return_X_y=True)
    imgs = (X / 16.0).reshape(-1, 8, 8)
    rng = np.random.default_rng(seed)
    clips = np.zeros((n, 1, frames, size, size), dtype=np.float32)
    dirs = rng.integers(0, 4, n)
    digits = np.zeros(n, dtype=int)
    span = size - 8                      # largest top-left coordinate that keeps the digit inside
    for i in range(n):
        k = rng.integers(len(y))
        digits[i] = y[k]
        dy, dx = DIRECTIONS[int(dirs[i])]

        def start(d):
            if d > 0:
                return int(rng.integers(0, span - (frames - 1) + 1))
            if d < 0:
                return int(rng.integers(frames - 1, span + 1))
            return int(rng.integers(0, span + 1))

        y0, x0 = start(dy), start(dx)
        for t in range(frames):
            yy, xx = y0 + dy * t, x0 + dx * t
            clips[i, 0, t, yy:yy + 8, xx:xx + 8] = imgs[k]
    return torch.tensor(clips), torch.tensor(dirs), torch.tensor(digits)


class FrameAverage(nn.Module):
    """A 2-D CNN applied to every frame independently; the logits are averaged over time (late fusion).
    It cannot tell the order of the frames."""

    def __init__(self, classes: int = 4):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                               nn.Linear(32, classes))

    def forward(self, x):
        B, C, T, H, W = x.shape
        return self.f(x.transpose(1, 2).reshape(B * T, C, H, W)).reshape(B, T, -1).mean(1)


class C3D(nn.Module):
    """3-D convolutions: each filter spans 3 frames, so the network sees how pixels change over time."""

    def __init__(self, classes: int = 4):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
                               nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                               nn.Linear(32, classes))

    def forward(self, x):
        return self.f(x)


class R2Plus1D(nn.Module):
    """(2+1)-D factorisation: a spatial 1 x 3 x 3 convolution followed by a temporal 3 x 1 x 1 one, with a
    non-linearity in between, in place of each 3 x 3 x 3 convolution."""

    def __init__(self, classes: int = 4, mid: int = 12):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(1, mid, (1, 3, 3), padding=(0, 1, 1)), nn.ReLU(),
                               nn.Conv3d(mid, 16, (3, 1, 1), padding=(1, 0, 0)), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
                               nn.Conv3d(16, 24, (1, 3, 3), padding=(0, 1, 1)), nn.ReLU(),
                               nn.Conv3d(24, 32, (3, 1, 1), padding=(1, 0, 0)), nn.ReLU(),
                               nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(32, classes))

    def forward(self, x):
        return self.f(x)


def fit_video(model: nn.Module, x, y, epochs: int = 15, lr: float = 3e-3, batch: int = 64, seed: int = 0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=g)
        for s in range(0, len(y), batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            nn.functional.cross_entropy(model(x[idx]), y[idx]).backward()
            opt.step()
    return model


@torch.no_grad()
def video_accuracy(model, x, y) -> float:
    model.eval()
    return (model(x).argmax(1) == y).float().mean().item()


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def iterative_lk(f0: np.ndarray, f1: np.ndarray, iters: int = 5, sigma: float = 2.0):
    """Lucas-Kanade at one scale, repeated: warp the second frame back by the current flow and solve for the
    remaining motion. Corrects the error of the linear approximation for motions of about a pixel."""
    return pyramid_lk(f0, f1, levels=1, sigma=sigma, iters=iters)


def moving_square_scene(frames: int = 20, n: int = 48, seed: int = 0, noise: float = 0.03):
    """A static textured background, a bright 8 x 8 square moving right 2 pixels per frame, and sensor noise.
    Returns the frames and the true mask of the square in each frame."""
    rng = np.random.default_rng(seed)
    bg = 0.5 * smooth_texture(n, seed + 1)
    vids, masks = [], []
    for t in range(frames):
        f = bg.copy()
        m = np.zeros((n, n), dtype=bool)
        x = 2 + 2 * t
        m[20:28, x:x + 8] = True
        f[m] = 0.9
        vids.append(f + rng.normal(0, noise, (n, n)))
        masks.append(m)
    return np.stack(vids), np.stack(masks)


def precision_recall(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    tp = (pred & truth).sum()
    return float(tp / max(pred.sum(), 1)), float(tp / max(truth.sum(), 1))
