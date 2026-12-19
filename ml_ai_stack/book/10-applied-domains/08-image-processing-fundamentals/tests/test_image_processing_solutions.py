import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from image_processing_solutions import blur_preserves_sum, downsample, equalize_by_hand, laplacian, shi_tomasi
from image_processing import checkerboard, equalize, harris_response, local_maxima, square_image


def test_equalize_by_hand():
    im = np.array([[0, 0, 1], [1, 1, 3]], dtype=np.uint8)
    assert (equalize_by_hand() == equalize(im)).all()


def test_laplacian_signs():
    L = laplacian(square_image())
    assert L[24, 12] < 0 < L[24, 11]
    assert L[24, 24] == 0 and L[2, 2] == 0


def test_blur_preserves_sum():
    assert blur_preserves_sum(np.random.default_rng(0).random((20, 20)), 1.5) < 1e-12


def test_downsample_aliasing():
    cb = checkerboard(64, 2)
    naive, smooth = downsample(cb, 4), downsample(cb, 4, sigma=2.0)
    assert naive.std() == 0 and naive.mean() in (0.0, 1.0)
    assert abs(smooth.mean() - 0.5) < 0.05 and smooth.std() < 0.05


def test_shi_tomasi_finds_the_same_corners():
    sq = square_image()
    st = shi_tomasi(sq)
    assert sorted(local_maxima(st, 0.1 * st.max())[:4]) == sorted(local_maxima(harris_response(sq), 0)[:4])
