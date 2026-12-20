"""Camera geometry and 3-D vision from scratch: pinhole projection, calibration by DLT, homographies with
RANSAC, the eight-point algorithm, triangulation, stereo depth, a PointNet-style classifier and NeRF-style
volume rendering. Chapter 10.11."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from scipy.linalg import rq


# ---------------------------------------------------------------- projection
def intrinsics(f: float, cx: float, cy: float, fy: float | None = None, skew: float = 0.0) -> np.ndarray:
    return np.array([[f, skew, cx], [0, f if fy is None else fy, cy], [0, 0, 1.0]])


def rot_xyz(ax: float, ay: float, az: float) -> np.ndarray:
    """Rotation matrix R = Rz Ry Rx from angles in degrees."""
    a, b, c = np.deg2rad([ax, ay, az])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """P = K [R | t]: world point X (homogeneous) -> image point x ~ P X."""
    return K @ np.hstack([R, t.reshape(3, 1)])


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(N, 3) world points -> (N, 2) pixels: multiply by P, divide by the third coordinate."""
    Xh = np.hstack([X, np.ones((len(X), 1))])
    x = Xh @ P.T
    return x[:, :2] / x[:, 2:3]


def distort(xn: np.ndarray, k1: float, k2: float) -> np.ndarray:
    """Radial lens distortion of normalised coordinates: x_d = x (1 + k1 r^2 + k2 r^4)."""
    r2 = (xn ** 2).sum(1, keepdims=True)
    return xn * (1 + k1 * r2 + k2 * r2 ** 2)


def undistort(xd: np.ndarray, k1: float, k2: float, iters: int = 20) -> np.ndarray:
    """Invert radial distortion by fixed-point iteration x <- x_d / (1 + k1 r(x)^2 + k2 r(x)^4)."""
    x = xd.copy()
    for _ in range(iters):
        r2 = (x ** 2).sum(1, keepdims=True)
        x = xd / (1 + k1 * r2 + k2 * r2 ** 2)
    return x


# ---------------------------------------------------------------- calibration (DLT)
def dlt_projection(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Estimate the 3 x 4 matrix P from >= 6 world-image correspondences: each gives two linear equations in
    the 12 entries of P; the solution is the right singular vector of the smallest singular value."""
    rows = []
    for (Xw, Yw, Zw), (u, v) in zip(X, x):
        Xh = [Xw, Yw, Zw, 1.0]
        rows.append([0, 0, 0, 0] + [-c for c in Xh] + [v * c for c in Xh])
        rows.append(Xh + [0, 0, 0, 0] + [-u * c for c in Xh])
    _, _, Vt = np.linalg.svd(np.array(rows))
    P = Vt[-1].reshape(3, 4)
    return P / np.linalg.norm(P[2, :3])


def decompose_projection(P: np.ndarray):
    """Split P = K [R | t] with RQ decomposition of the left 3 x 3 block; fix signs so K has a positive
    diagonal, then normalise K[2, 2] = 1."""
    K, R = rq(P[:, :3])
    S = np.diag(np.sign(np.diag(K)))
    K, R = K @ S, S @ R
    if np.linalg.det(R) < 0:
        R, P = -R, -P
    t = np.linalg.solve(K, P[:, 3])
    return K / K[2, 2], R, t


def reprojection_error(P: np.ndarray, X: np.ndarray, x: np.ndarray) -> float:
    """Root-mean-square distance in pixels between observed points and the projections of their 3-D points."""
    return float(np.sqrt(np.mean(np.sum((project(P, X) - x) ** 2, 1))))


# ---------------------------------------------------------------- homographies
def normalise_points(p: np.ndarray):
    """Hartley normalisation: translate to zero mean and scale so the mean distance from the origin is sqrt(2)."""
    c = p.mean(0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - c, axis=1))
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    ph = np.hstack([p, np.ones((len(p), 1))]) @ T.T
    return ph[:, :2], T


def apply_h(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    ph = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


def dlt_homography(src: np.ndarray, dst: np.ndarray, normalise: bool = True) -> np.ndarray:
    """H with dst ~ H src from >= 4 point pairs, by DLT on (optionally) normalised coordinates."""
    if normalise:
        s, Ts = normalise_points(src)
        d, Td = normalise_points(dst)
    else:
        s, d, Ts, Td = src, dst, np.eye(3), np.eye(3)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(rows))
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def ransac_homography(src, dst, thresh: float = 2.0, iters: int = 500, seed: int = 0):
    """Fit H to random 4-point samples, keep the one with most inliers (transfer error < thresh pixels),
    then refit on all its inliers. Returns H and the inlier mask."""
    rng = np.random.default_rng(seed)
    best = np.zeros(len(src), dtype=bool)
    for _ in range(iters):
        idx = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt_homography(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm(apply_h(H, src) - dst, axis=1)
        inl = err < thresh
        if inl.sum() > best.sum():
            best = inl
    return dlt_homography(src[best], dst[best]), best


# ---------------------------------------------------------------- two views
def skew(t: np.ndarray) -> np.ndarray:
    """[t]_x, the matrix with [t]_x v = t x v."""
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def fundamental_from_cameras(K1, R1, t1, K2, R2, t2) -> np.ndarray:
    """F = K2^-T [t]_x R K1^-1 for the relative pose R = R2 R1^T, t = t2 - R t1."""
    R = R2 @ R1.T
    t = t2 - R @ t1
    F = np.linalg.inv(K2).T @ skew(t) @ R @ np.linalg.inv(K1)
    return F / np.linalg.norm(F)


def eight_point(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Normalised eight-point algorithm: x2^T F x1 = 0 is linear in the 9 entries of F; solve by SVD, then
    force rank 2 by zeroing the smallest singular value."""
    a, T1 = normalise_points(x1)
    b, T2 = normalise_points(x2)
    A = np.array([[u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, 1] for (u1, v1), (u2, v2) in zip(a, b)])
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F)
    F = U @ np.diag([S[0], S[1], 0]) @ Vt
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)


def epipolar_distance(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Distance in pixels from each x2 to the epipolar line F x1 in the second image."""
    l = np.hstack([x1, np.ones((len(x1), 1))]) @ F.T
    num = np.abs(np.sum(l * np.hstack([x2, np.ones((len(x2), 1))]), 1))
    return num / np.hypot(l[:, 0], l[:, 1])


def triangulate(P1, P2, x1, x2) -> np.ndarray:
    """Linear triangulation: for each pair, stack u P[2] - P[0] and v P[2] - P[1] from both cameras and take the
    null vector."""
    out = []
    for (u1, v1), (u2, v2) in zip(x1, x2):
        A = np.array([u1 * P1[2] - P1[0], v1 * P1[2] - P1[1], u2 * P2[2] - P2[0], v2 * P2[2] - P2[1]])
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        out.append(X[:3] / X[3])
    return np.array(out)


# ---------------------------------------------------------------- stereo
def random_dot_stereo(h: int = 48, w: int = 64, disparity_fg: int = 8, disparity_bg: int = 2, noise: float = 0.0,
                      seed: int = 0):
    """A random-dot stereo pair: background at small disparity, a central square at large disparity.
    A point at column x in the left image appears at x - d in the right. `noise` adds independent sensor
    noise to each image."""
    rng = np.random.default_rng(seed)
    D = np.full((h, w), disparity_bg)
    D[h // 4:3 * h // 4, w // 4:3 * w // 4] = disparity_fg
    big = rng.random((h, w + 32))
    left = big[:, :w]
    right = np.zeros_like(left)
    for y in range(h):
        for x in range(w):
            right[y, x] = big[y, x + D[y, x]] if x + D[y, x] < w + 32 else 0.0
    left = left + noise * rng.normal(size=left.shape)
    right = right + noise * rng.normal(size=right.shape)
    return left, right, D


def block_matching(left: np.ndarray, right: np.ndarray, max_disp: int = 12, half: int = 3) -> np.ndarray:
    """For each left pixel, the disparity d in [0, max_disp] whose right-image block at x - d has the smallest
    sum of squared differences."""
    from scipy.ndimage import uniform_filter
    h, w = left.shape
    costs = np.full((max_disp + 1, h, w), np.inf)
    for d in range(max_disp + 1):
        diff = np.full((h, w), np.inf)
        diff[:, d:] = (left[:, d:] - right[:, :w - d]) ** 2
        costs[d] = uniform_filter(np.where(np.isinf(diff), 10.0, diff), 2 * half + 1, mode="nearest")
    return costs.argmin(0)


def depth_from_disparity(d: np.ndarray, f: float, baseline: float) -> np.ndarray:
    """Z = f B / d for rectified cameras with focal length f (pixels) and baseline B."""
    return np.where(d > 0, f * baseline / np.maximum(d, 1e-9), np.inf)


# ---------------------------------------------------------------- point clouds
def sample_shape(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """n points on the surface of a unit sphere, cube or cylinder, randomly rotated."""
    if kind == "sphere":
        p = rng.normal(size=(n, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
    elif kind == "cube":
        p = rng.uniform(-1, 1, (n, 3))
        face = rng.integers(0, 3, n)
        p[np.arange(n), face] = rng.choice([-1.0, 1.0], n)
    else:
        th = rng.uniform(0, 2 * np.pi, n)
        p = np.stack([np.cos(th), np.sin(th), rng.uniform(-1, 1, n)], 1)
    return p @ rot_xyz(*rng.uniform(0, 360, 3)).T


class PointNetTiny(nn.Module):
    """Shared per-point MLP, then a symmetric max over points, then a classifier: the output does not depend
    on the order of the points."""

    def __init__(self, classes: int = 3, width: int = 64):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(3, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, classes))

    def forward(self, pts: torch.Tensor) -> torch.Tensor:   # (B, N, 3)
        return self.head(self.point(pts).max(1).values)


# ---------------------------------------------------------------- volume rendering
def render_ray(sigmas: np.ndarray, colors: np.ndarray, deltas: np.ndarray):
    """NeRF's quadrature: alpha_i = 1 - exp(-sigma_i delta_i), T_i = prod_{j<i} (1 - alpha_j),
    weights w_i = T_i alpha_i, colour = sum w_i c_i. Returns the colour, the weights and the transmittance left."""
    alpha = 1 - np.exp(-sigmas * deltas)
    T = np.concatenate([[1.0], np.cumprod(1 - alpha)[:-1]])
    w = T * alpha
    return (w[:, None] * colors).sum(0), w, float(np.prod(1 - alpha))
