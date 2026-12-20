import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from camera_geometry_solutions import (depth_error, essential_from_fundamental, expected_depth, focal_from_fov,
                                       homography_from_rotation, ransac_rounds)
from camera_geometry import (apply_h, dlt_homography, fundamental_from_cameras, intrinsics, project,
                             projection_matrix, rot_xyz)


def test_focal_from_fov():
    assert focal_from_fov(640, 90) == pytest.approx(320)
    assert focal_from_fov(1920, 60) == pytest.approx(1662.77, rel=1e-4)


def test_ransac_rounds():
    assert ransac_rounds(0.5, 4) == 72
    assert ransac_rounds(0.5, 8) > 10 * ransac_rounds(0.5, 4)


def test_essential_has_two_equal_singular_values():
    K = intrinsics(600, 320, 240)
    F = fundamental_from_cameras(K, np.eye(3), np.zeros(3), K, rot_xyz(3, 12, 1), np.array([1.0, 0.1, 0.2]))
    s = np.linalg.svd(essential_from_fundamental(F, K, K), compute_uv=False)
    assert s == pytest.approx([1, 1, 0], abs=1e-8)


def test_depth_error():
    assert depth_error(10, 800, 0.1) == pytest.approx(1.25)
    assert depth_error(20, 800, 0.1) == pytest.approx(4 * depth_error(10, 800, 0.1))


def test_rotation_only_homography_matches_projection():
    rng = np.random.default_rng(0)
    K = intrinsics(500, 250, 200)
    R2 = rot_xyz(2, 15, -3)
    X = rng.uniform(-1, 1, (30, 3)) * [1, 1, 0] + [0, 0, 1] * rng.uniform(3, 30, (30, 1))
    x1 = project(projection_matrix(K, np.eye(3), np.zeros(3)), X)
    x2 = project(projection_matrix(K, R2, np.zeros(3)), X)
    H = homography_from_rotation(K, R2)
    assert np.allclose(apply_h(H, x1), x2, atol=1e-8)
    assert np.allclose(dlt_homography(x1, x2), H, atol=1e-8)


def test_expected_depth():
    assert expected_depth(np.array([0.0, 1e3, 0.0]), np.array([1.0, 2.0, 3.0]), np.ones(3)) == pytest.approx(2.0)
