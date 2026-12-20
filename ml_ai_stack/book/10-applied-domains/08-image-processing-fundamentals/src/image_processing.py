"""Classical image processing from scratch with NumPy: colour, histograms, filtering, edges, corners,
geometric warps and morphology. Chapter 10.8."""
from __future__ import annotations

import numpy as np

LUMA_601 = np.array([0.299, 0.587, 0.114])


# ---------------------------------------------------------------- colour
def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Luma Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601 weights), as float in the input's range."""
    return rgb[..., :3].astype(np.float64) @ LUMA_601


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB in [0, 1] to HSV with H, S, V in [0, 1]. H is the angle on the colour hexagon divided by 360 degrees."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    delta = mx - mn
    h = np.zeros_like(mx)
    safe = np.where(delta == 0, 1, delta)
    rc, gc, bc = (mx - r) / safe, (mx - g) / safe, (mx - b) / safe
    h = np.where(mx == r, bc - gc, np.where(mx == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(delta == 0, 0.0, (h / 6.0) % 1.0)
    s = np.where(mx == 0, 0.0, delta / np.where(mx == 0, 1, mx))
    return np.stack([h, s, mx], -1)


# ---------------------------------------------------------------- histograms and point operations
def histogram(gray_u8: np.ndarray, bins: int = 256) -> np.ndarray:
    """Count of each intensity 0..255 in a uint8 image."""
    return np.bincount(gray_u8.ravel(), minlength=bins)


def equalize(gray_u8: np.ndarray) -> np.ndarray:
    """Histogram equalisation: map each level v to round(255 * (cdf(v) - cdf_min) / (N - cdf_min))."""
    cdf = np.cumsum(histogram(gray_u8))
    cdf_min = cdf[cdf > 0][0]
    n = gray_u8.size
    lut = np.clip(np.round(255 * (cdf - cdf_min) / max(n - cdf_min, 1)), 0, 255).astype(np.uint8)
    return lut[gray_u8]


def gamma(img01: np.ndarray, g: float) -> np.ndarray:
    """Power-law point operation out = in ** g on values in [0, 1]. g < 1 brightens, g > 1 darkens."""
    return np.clip(img01, 0, 1) ** g


# ---------------------------------------------------------------- filtering
def correlate2d(img: np.ndarray, k: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """out[i, j] = sum_{u, v} k[u, v] * img[i + u - r, j + v - c] with edge padding by reflection
    (the same convention as scipy.ndimage.correlate with mode='reflect')."""
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    pad = np.pad(img.astype(np.float64), ((ph, kh - 1 - ph), (pw, kw - 1 - pw)), mode="symmetric" if mode == "reflect" else mode)
    out = np.zeros(img.shape, dtype=np.float64)
    for u in range(kh):
        for v in range(kw):
            out += k[u, v] * pad[u:u + img.shape[0], v:v + img.shape[1]]
    return out


def gaussian_kernel1d(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Normalised samples of exp(-x^2 / (2 sigma^2)) for |x| <= ceil(truncate * sigma)."""
    r = int(truncate * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian: a row pass then a column pass, O(r) per pixel instead of O(r^2)."""
    k = gaussian_kernel1d(sigma)
    return correlate2d(correlate2d(img, k[None, :]), k[:, None])


def box_blur(img: np.ndarray, size: int) -> np.ndarray:
    return correlate2d(img, np.full((size, size), 1.0 / size ** 2))


def unsharp_mask(img: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Sharpen: img + amount * (img - blur(img)). Adds back the high frequencies the blur removed."""
    return img + amount * (img - gaussian_blur(img, sigma))


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def sobel(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical derivatives: smoothing [1, 2, 1] across, difference [-1, 0, 1] along."""
    return correlate2d(img, SOBEL_X), correlate2d(img, SOBEL_Y)


def gradient_magnitude_orientation(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = sobel(img)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def non_max_suppression(mag: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Keep a pixel only if its magnitude is at least that of both neighbours along the gradient direction
    (quantised to 0, 45, 90, 135 degrees). Thins edges to one pixel."""
    ang = (np.rad2deg(theta) + 180) % 180
    q = (np.round(ang / 45) % 4).astype(int)
    offsets = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}
    p = np.pad(mag, 1)
    H, W = mag.shape
    out = np.zeros_like(mag)
    for d, (di, dj) in offsets.items():
        a = p[1 + di:1 + di + H, 1 + dj:1 + dj + W]
        b = p[1 - di:1 - di + H, 1 - dj:1 - dj + W]
        keep = (q == d) & (mag >= a) & (mag >= b)
        out[keep] = mag[keep]
    return out


def hysteresis(nms: np.ndarray, low: float, high: float) -> np.ndarray:
    """Strong pixels (>= high) are edges; weak ones (>= low) become edges if 8-connected to a strong one."""
    strong = nms >= high
    weak = nms >= low
    edges = strong.copy()
    while True:
        grown = edges.copy()
        p = np.pad(edges, 1)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                grown |= p[1 + di:1 + di + edges.shape[0], 1 + dj:1 + dj + edges.shape[1]]
        grown &= weak
        if (grown == edges).all():
            return edges
        edges = grown


def canny(img: np.ndarray, sigma: float, low: float, high: float) -> np.ndarray:
    """Canny edge detector: Gaussian blur, Sobel gradient, non-maximum suppression, hysteresis."""
    mag, theta = gradient_magnitude_orientation(gaussian_blur(img, sigma))
    return hysteresis(non_max_suppression(mag, theta), low, high)


def harris_response(img: np.ndarray, sigma: float = 1.0, k: float = 0.05) -> np.ndarray:
    """Harris corner measure R = det(M) - k trace(M)^2, M the Gaussian-weighted structure tensor
    [[Ix^2, Ix Iy], [Ix Iy, Iy^2]]. Large positive R: corner; negative: edge; near zero: flat."""
    gx, gy = sobel(img)
    a, b, c = gaussian_blur(gx * gx, sigma), gaussian_blur(gx * gy, sigma), gaussian_blur(gy * gy, sigma)
    return a * c - b * b - k * (a + c) ** 2


def local_maxima(resp: np.ndarray, threshold: float, radius: int = 2) -> list[tuple[int, int]]:
    """Pixels above threshold that are the maximum of their (2 radius + 1)^2 window, sorted by response."""
    H, W = resp.shape
    p = np.pad(resp, radius, constant_values=-np.inf)
    mx = np.full_like(resp, -np.inf)
    for di in range(2 * radius + 1):
        for dj in range(2 * radius + 1):
            mx = np.maximum(mx, p[di:di + H, dj:dj + W])
    ys, xs = np.nonzero((resp >= mx) & (resp > threshold))
    order = np.argsort(-resp[ys, xs], kind="stable")
    return [(int(ys[i]), int(xs[i])) for i in order]


# ---------------------------------------------------------------- geometry
def bilinear_sample(img: np.ndarray, y: np.ndarray, x: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Value at real coordinates (y, x) as the area-weighted mean of the four surrounding pixels."""
    H, W = img.shape
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    dy, dx = y - y0, x - x0
    out = np.zeros(y.shape, dtype=np.float64)
    for oy, ox, w in ((0, 0, (1 - dy) * (1 - dx)), (0, 1, (1 - dy) * dx), (1, 0, dy * (1 - dx)), (1, 1, dy * dx)):
        yy, xx = y0 + oy, x0 + ox
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        out += w * np.where(ok, img[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)], fill)
    return out


def rotation_about(center: tuple[float, float], degrees: float) -> np.ndarray:
    """3 x 3 homogeneous matrix rotating (row, col) points by `degrees` counter-clockwise about `center`."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    cy, cx = center
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    T = np.array([[1, 0, cy], [0, 1, cx], [0, 0, 1.0]])
    Ti = np.array([[1, 0, -cy], [0, 1, -cx], [0, 0, 1.0]])
    return T @ R @ Ti


def warp_affine(img: np.ndarray, A: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Inverse mapping: for every output pixel p, sample the input at A^-1 p, so the output has no holes."""
    H, W = img.shape
    Ai = np.linalg.inv(A)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    src = Ai @ np.stack([yy.ravel(), xx.ravel(), np.ones(H * W)])
    return bilinear_sample(img, src[0].reshape(H, W), src[1].reshape(H, W), fill)


# ---------------------------------------------------------------- morphology
def dilate(mask: np.ndarray, size: int = 3) -> np.ndarray:
    r = size // 2
    p = np.pad(mask, r)
    out = np.zeros_like(mask)
    for di in range(size):
        for dj in range(size):
            out |= p[di:di + mask.shape[0], dj:dj + mask.shape[1]]
    return out


def erode(mask: np.ndarray, size: int = 3) -> np.ndarray:
    return ~dilate(~mask, size)


def opening(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Erode then dilate: removes specks smaller than the structuring element, keeps larger shapes."""
    return dilate(erode(mask, size), size)


def closing(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Dilate then erode: fills holes and gaps smaller than the structuring element."""
    return erode(dilate(mask, size), size)


# ---------------------------------------------------------------- test images
def checkerboard(n: int = 64, square: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    return (((yy // square) + (xx // square)) % 2).astype(np.float64)


def square_image(n: int = 48, lo: int = 12, hi: int = 36) -> np.ndarray:
    img = np.zeros((n, n))
    img[lo:hi, lo:hi] = 1.0
    return img


def psnr(clean: np.ndarray, noisy: np.ndarray, peak: float = 255.0) -> float:
    """Peak signal-to-noise ratio 10 log10(peak^2 / MSE) in decibels."""
    mse = np.mean((clean.astype(np.float64) - noisy) ** 2)
    return float(10 * np.log10(peak ** 2 / mse))


def patches(img: np.ndarray, size: int = 3) -> np.ndarray:
    """All size x size patches of the interior of img, one per row (im2col without padding)."""
    H, W = img.shape
    cols = [img[u:H - size + 1 + u, v:W - size + 1 + v].ravel() for u in range(size) for v in range(size)]
    return np.stack(cols, 1)


def forward_warp_holes(img: np.ndarray, A: np.ndarray) -> int:
    """Push every input pixel to round(A p) and count output pixels inside the warped shape that received
    nothing. Inverse mapping (warp_affine) never leaves such holes."""
    H, W = img.shape
    out = np.zeros((H, W), dtype=bool)
    ys, xs = np.nonzero(img > 0)
    dst = A @ np.stack([ys, xs, np.ones(len(ys))])
    yy, xx = np.round(dst[0]).astype(int), np.round(dst[1]).astype(int)
    ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    out[yy[ok], xx[ok]] = True
    filled = closing(out, 3)
    return int((filled & ~out).sum())
