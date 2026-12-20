"""Keypoint detection and pose estimation from scratch: Gaussian heatmaps and how to decode them, direct
regression against heatmap networks, PCK and OKS, flip test-time augmentation, bottom-up grouping of
keypoints into instances, Procrustes alignment and lifting 2-D poses to 3-D. Chapter 10.12."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment

N_JOINTS = 3            # shoulder, elbow, wrist
LIMBS = [(0, 1), (1, 2)]


# ---------------------------------------------------------------- heatmaps
def gaussian_heatmap(h: int, w: int, x: float, y: float, sigma: float = 1.5) -> np.ndarray:
    """A heatmap with a Gaussian bump of standard deviation sigma at the (possibly fractional) point (x, y)."""
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


def decode_argmax(hm: np.ndarray) -> tuple[float, float]:
    """The integer location of the maximum: quantised to the heatmap grid."""
    y, x = np.unravel_index(np.argmax(hm), hm.shape)
    return float(x), float(y)


def decode_quarter_offset(hm: np.ndarray) -> tuple[float, float]:
    """The common trick: move the argmax a quarter pixel towards the higher neighbour."""
    x, y = decode_argmax(hm)
    xi, yi = int(x), int(y)
    h, w = hm.shape
    if 0 < xi < w - 1:
        x += 0.25 * np.sign(hm[yi, xi + 1] - hm[yi, xi - 1])
    if 0 < yi < h - 1:
        y += 0.25 * np.sign(hm[yi + 1, xi] - hm[yi - 1, xi])
    return x, y


def decode_soft_argmax(hm: np.ndarray, beta: float = 1.0, window: int | None = 3) -> tuple[float, float]:
    """The expected location under softmax(beta * hm), optionally restricted to a window around the argmax so
    that distant noise does not pull the estimate. Sub-pixel, and differentiable when done in torch."""
    h, w = hm.shape
    yy, xx = np.mgrid[0:h, 0:w]
    p = np.exp(beta * (hm - hm.max()))
    if window is not None:
        x0, y0 = decode_argmax(hm)
        p = p * ((np.abs(xx - x0) <= window) & (np.abs(yy - y0) <= window))
    p = p / p.sum()
    return float((p * xx).sum()), float((p * yy).sum())


def decode_taylor(hm: np.ndarray) -> tuple[float, float]:
    """Fit a quadratic to log(hm) around the maximum (one Newton step): exact for a Gaussian bump."""
    x, y = decode_argmax(hm)
    xi, yi = int(x), int(y)
    h, w = hm.shape
    if not (0 < xi < w - 1 and 0 < yi < h - 1):
        return x, y
    L = np.log(np.maximum(hm, 1e-10))
    dx = 0.5 * (L[yi, xi + 1] - L[yi, xi - 1])
    dy = 0.5 * (L[yi + 1, xi] - L[yi - 1, xi])
    dxx = L[yi, xi + 1] - 2 * L[yi, xi] + L[yi, xi - 1]
    dyy = L[yi + 1, xi] - 2 * L[yi, xi] + L[yi - 1, xi]
    return x - dx / dxx if dxx < 0 else x, y - dy / dyy if dyy < 0 else y


# ---------------------------------------------------------------- synthetic arms
def random_arm(rng: np.random.Generator, size: int = 32, margin: float = 4.0) -> np.ndarray:
    """Three joints of an arm with upper-arm and forearm lengths of about a quarter of the image."""
    while True:
        s = rng.uniform(margin, size - margin, 2)
        a1 = rng.uniform(0, 2 * np.pi)
        a2 = a1 + rng.uniform(-2.4, 2.4)
        l1, l2 = rng.uniform(7, 10), rng.uniform(6, 9)
        e = s + l1 * np.array([np.cos(a1), np.sin(a1)])
        wr = e + l2 * np.array([np.cos(a2), np.sin(a2)])
        j = np.stack([s, e, wr])
        if (j >= margin).all() and (j <= size - 1 - margin).all():
            return j


def draw_arm(img: np.ndarray, joints: np.ndarray, width: float = 1.0) -> np.ndarray:
    """Draw the two limbs as anti-aliased lines and the joints as blobs of different brightness so that the
    network can tell shoulder from wrist."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    for a, b in LIMBS:
        p, q = joints[a], joints[b]
        d = q - p
        tt = np.clip(((xx - p[0]) * d[0] + (yy - p[1]) * d[1]) / (d @ d), 0, 1)
        dist = np.hypot(xx - (p[0] + tt * d[0]), yy - (p[1] + tt * d[1]))
        img = np.maximum(img, 0.6 * np.clip(1.5 - dist / width, 0, 1))
    for k, (x, y) in enumerate(joints):
        r = [2.2, 1.6, 1.0][k]
        img = np.maximum(img, np.clip(r + 0.5 - np.hypot(xx - x, yy - y), 0, 1))
    return img


def make_arm_dataset(n: int, size: int = 32, noise: float = 0.15, seed: int = 0):
    """Images (n, 1, size, size) and joints (n, 3, 2) in pixel coordinates (x, y)."""
    rng = np.random.default_rng(seed)
    imgs, joints = [], []
    for _ in range(n):
        j = random_arm(rng, size)
        img = draw_arm(np.zeros((size, size)), j) + noise * rng.normal(size=(size, size))
        imgs.append(img)
        joints.append(j)
    return torch.tensor(np.array(imgs)[:, None], dtype=torch.float32), np.array(joints)


def heatmap_targets(joints: np.ndarray, size: int, stride: int = 1, sigma: float = 1.5) -> torch.Tensor:
    """(n, J, size/stride, size/stride) Gaussian heatmaps at the joint positions divided by the stride."""
    s = size // stride
    out = np.zeros((len(joints), joints.shape[1], s, s), dtype=np.float32)
    for i, jj in enumerate(joints):
        for k, (x, y) in enumerate(jj):
            out[i, k] = gaussian_heatmap(s, s, x / stride, y / stride, sigma / stride)
    return torch.tensor(out)


# ---------------------------------------------------------------- networks
class RegressNet(nn.Module):
    """Convolutions, global pooling and a linear layer that outputs 2J coordinates directly."""

    def __init__(self, joints: int = N_JOINTS, width: int = 32):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Flatten(),
                               nn.Linear(width * 64, 128), nn.ReLU(), nn.Linear(128, 2 * joints))
        self.j = joints

    def forward(self, x):
        return self.f(x).view(-1, self.j, 2) * 32.0


class HeatmapNet(nn.Module):
    """A small fully convolutional encoder-decoder: one heatmap per joint at full resolution."""

    def __init__(self, joints: int = N_JOINTS, width: int = 32):
        super().__init__()
        self.down = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.ReLU(),
                                  nn.Conv2d(width, width, 3, padding=4, dilation=4), nn.ReLU(),
                                  nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.ReLU())
        self.out = nn.Conv2d(width, joints, 1)

    def forward(self, x):
        return self.out(self.down(x))


def fit(net: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 15, lr: float = 2e-3,
        batch: int = 64, seed: int = 0) -> nn.Module:
    """Train with Adam and mean squared error on whatever the network outputs (coordinates or heatmaps)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr)
    n = len(x)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = ((net(x[idx]) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def predict_heatmap_joints(net: nn.Module, x: torch.Tensor, decoder=decode_taylor) -> np.ndarray:
    with torch.no_grad():
        hms = net(x).numpy()
    return np.array([[decoder(h) for h in hm] for hm in hms])


def predict_regress_joints(net: nn.Module, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return net(x).numpy()


# ---------------------------------------------------------------- metrics
def mean_error(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true, axis=-1).mean())


def pck(pred: np.ndarray, true: np.ndarray, threshold: float) -> float:
    """Percentage of correct keypoints: fraction within `threshold` pixels of the truth."""
    return float((np.linalg.norm(pred - true, axis=-1) <= threshold).mean())


def oks(pred: np.ndarray, true: np.ndarray, area: float, kappas: np.ndarray) -> float:
    """COCO's object keypoint similarity for one instance: mean over joints of exp(-d^2 / (2 s^2 k^2)) with
    s^2 the object area and k a per-joint tolerance."""
    d2 = ((pred - true) ** 2).sum(-1)
    return float(np.exp(-d2 / (2 * area * kappas ** 2)).mean())


# ---------------------------------------------------------------- flip test-time augmentation
def flip_predict(net: nn.Module, x: torch.Tensor, flip_pairs: list[tuple[int, int]] | None = None) -> torch.Tensor:
    """Average the heatmaps of the image and of its mirror image (flipped back, with left/right joints
    swapped)."""
    with torch.no_grad():
        a = net(x)
        b = net(torch.flip(x, dims=[3])).flip(dims=[3])
        if flip_pairs:
            order = list(range(b.shape[1]))
            for i, j in flip_pairs:
                order[i], order[j] = j, i
            b = b[:, order]
    return (a + b) / 2


# ---------------------------------------------------------------- bottom-up grouping
def find_peaks(hm: np.ndarray, threshold: float = 0.3, radius: int = 2) -> np.ndarray:
    """All local maxima above threshold (non-maximum suppression in a (2r+1)^2 window), as (x, y) rows."""
    from scipy.ndimage import maximum_filter
    peaks = (hm == maximum_filter(hm, size=2 * radius + 1)) & (hm > threshold)
    ys, xs = np.nonzero(peaks)
    return np.stack([xs, ys], 1).astype(float) if len(xs) else np.zeros((0, 2))


def limb_score(img: np.ndarray, p: np.ndarray, q: np.ndarray, samples: int = 10) -> float:
    """Mean image intensity along the segment p-q: high if a limb is drawn there. OpenPose's part affinity
    fields learn a vector field that plays this role on real images."""
    ts = np.linspace(0.15, 0.85, samples)
    pts = p[None] + ts[:, None] * (q - p)[None]
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, img.shape[1] - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, img.shape[0] - 1)
    return float(img[yi, xi].mean())


def group_instances(img: np.ndarray, candidates: list[np.ndarray]) -> list[np.ndarray]:
    """Assemble people limb by limb: match joint candidates of each limb with the Hungarian algorithm on the
    limb score, then chain the matches. candidates[k] holds the (x, y) peaks of joint k."""
    people = [[c] for c in candidates[0]]
    for a, b in LIMBS:
        ends = [p[a] for p in people]
        if not ends or len(candidates[b]) == 0:
            break
        score = np.array([[limb_score(img, e, c) for c in candidates[b]] for e in ends])
        rows, cols = linear_sum_assignment(-score)
        for r, c in zip(rows, cols):
            people[r].append(candidates[b][c])
    return [np.array(p) for p in people if len(p) == N_JOINTS]


def two_arm_image(rng: np.random.Generator, size: int = 40, noise: float = 0.05, min_dist: float = 3.0):
    """Two arms in one image whose joints are at least min_dist apart; the limbs may cross."""
    while True:
        a = random_arm(rng, size, margin=4)
        b = random_arm(rng, size, margin=4)
        if np.min(np.linalg.norm(a[:, None] - b[None], axis=-1)) > min_dist:
            break
    img = draw_arm(draw_arm(np.zeros((size, size)), a), b)
    return img + noise * rng.normal(size=img.shape), np.stack([a, b])


def nearest_grouping(candidates: list[np.ndarray]) -> list[np.ndarray]:
    """A baseline that ignores the image: chain each joint to the nearest candidate of the next joint."""
    people = []
    for s in candidates[0]:
        p = [s]
        for a, b in LIMBS:
            d = np.linalg.norm(candidates[b] - p[a], axis=1)
            p.append(candidates[b][int(np.argmin(d))])
        people.append(np.array(p))
    return people


def match_people(pred: list[np.ndarray], true: np.ndarray, tol: float = 2.0) -> float:
    """Fraction of true instances whose every joint is within tol of some predicted instance's joints."""
    ok = 0
    for t in true:
        ok += any(np.all(np.linalg.norm(p - t, axis=1) <= tol) for p in pred)
    return ok / len(true)


# ---------------------------------------------------------------- 3-D
def procrustes_align(pred: np.ndarray, true: np.ndarray, scale: bool = True) -> np.ndarray:
    """The similarity transform (rotation, optional scale, translation) that best maps pred onto true in the
    least-squares sense, applied to pred. Solved by SVD of the cross-covariance (Kabsch / Umeyama)."""
    mp, mt = pred.mean(0), true.mean(0)
    A, B = pred - mp, true - mt
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0] * (A.shape[1] - 1) + [d])
    Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A ** 2).sum() if scale else 1.0
    return s * A @ Rm + mt


def mpjpe(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean per-joint position error."""
    return float(np.linalg.norm(pred - true, axis=-1).mean())


def random_3d_arms(n: int, seed: int = 0) -> np.ndarray:
    """(n, 3, 3) arms with fixed bone lengths 1.0 and 0.8, shoulder at the origin, random directions."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    e = 1.0 * u
    w = e + 0.8 * v
    return np.stack([np.zeros((n, 3)), e, w], 1)


def lift_baseline(p2d: np.ndarray, bones=(1.0, 0.8)) -> np.ndarray:
    """Recover depth from orthographic 2-D joints and known bone lengths: |dz| = sqrt(L^2 - |dxy|^2). The sign
    of each dz is unknown; this baseline always picks +, which is the depth ambiguity of a single view."""
    out = np.zeros(p2d.shape[:-1] + (3,))
    out[..., :2] = p2d
    for k, L in enumerate(bones, start=1):
        dxy = p2d[:, k] - p2d[:, k - 1]
        dz = np.sqrt(np.clip(L ** 2 - (dxy ** 2).sum(1), 0, None))
        out[:, k, 2] = out[:, k - 1, 2] + dz
    return out
