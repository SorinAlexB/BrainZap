import numpy as np
import pytest
import scipy.ndimage as ndi
from matplotlib.colors import rgb_to_hsv as mpl_hsv

from image_processing import (bilinear_sample, canny, checkerboard, closing, correlate2d, dilate, equalize, erode,
                              forward_warp_holes, gaussian_blur, gaussian_kernel1d, harris_response, histogram,
                              local_maxima, non_max_suppression, opening, patches, psnr, rgb_to_hsv, rotation_about,
                              sobel, square_image, to_gray, warp_affine)

rng = np.random.default_rng(0)
IMG = rng.random((30, 37)) * 255


def test_gray_and_hsv_match_references():
    rgb = rng.random((8, 9, 3))
    assert np.allclose(to_gray(rgb), rgb @ np.array([0.299, 0.587, 0.114]))
    assert np.allclose(rgb_to_hsv(rgb), mpl_hsv(rgb))


def test_equalize_is_monotone_and_spreads():
    im = (100 + rng.integers(0, 20, (50, 50))).astype(np.uint8)
    eq = equalize(im)
    assert eq.min() == 0 and eq.max() == 255
    order = np.argsort(im.ravel(), kind="stable")
    assert np.all(np.diff(eq.ravel()[order].astype(int)) >= 0)
    assert histogram(im).sum() == im.size


def test_filters_match_scipy():
    assert np.allclose(correlate2d(IMG, np.arange(9.0).reshape(3, 3)), ndi.correlate(IMG, np.arange(9.0).reshape(3, 3), mode="reflect"))
    assert np.allclose(gaussian_blur(IMG, 1.3), ndi.gaussian_filter(IMG, 1.3))
    gx, gy = sobel(IMG)
    assert np.allclose(gx, ndi.sobel(IMG, axis=1)) and np.allclose(gy, ndi.sobel(IMG, axis=0))
    assert gaussian_kernel1d(2.0).sum() == pytest.approx(1.0)


def test_warp_matches_scipy_and_bilinear_is_exact_on_planes():
    A = rotation_about((14.5, 18.0), 17)
    Ai = np.linalg.inv(A)
    ref = ndi.affine_transform(IMG, Ai[:2, :2], offset=Ai[:2, 2], order=1, mode="grid-constant")
    assert np.allclose(warp_affine(IMG, A), ref)
    plane = 2 * np.arange(10)[:, None] + 3 * np.arange(12)[None, :]
    y, x = rng.random(20) * 8, rng.random(20) * 10
    assert np.allclose(bilinear_sample(plane.astype(float), y, x), 2 * y + 3 * x)


def test_morphology_matches_scipy():
    m = rng.random((25, 25)) > 0.6
    k = np.ones((3, 3))
    assert (dilate(m) == ndi.binary_dilation(m, k)).all()
    assert (opening(m) == ndi.binary_opening(m, k)).all()
    assert (closing(m)[2:-2, 2:-2] == ndi.binary_closing(m, k)[2:-2, 2:-2]).all()
    assert (erode(m) <= m).all()


def test_edges_and_corners_on_square():
    sq = square_image()
    e = canny(sq, 1.0, 0.1, 0.3)
    assert e.sum() > 0 and not e[24, 24] and not e[2, 2]
    R = harris_response(sq)
    assert sorted(local_maxima(R, 0.1 * R.max())[:4]) == [(12, 12), (12, 35), (35, 12), (35, 35)]
    assert R[12, 24] < 0 < R[12, 12]


def test_nms_thins_a_thick_ridge():
    mag = np.zeros((5, 7))
    mag[:, 2], mag[:, 3], mag[:, 4] = 1, 3, 1
    out = non_max_suppression(mag, np.zeros_like(mag))
    assert (out[:, 3] == 3).all() and out[:, [2, 4]].sum() == 0


def test_misc_helpers():
    assert psnr(np.zeros(4), np.ones(4)) == pytest.approx(20 * np.log10(255))
    assert patches(np.arange(16.0).reshape(4, 4)).shape == (4, 9)
    assert forward_warp_holes(square_image(), rotation_about((23.5, 23.5), 30)) > 0
    assert checkerboard(8, 2).mean() == 0.5
