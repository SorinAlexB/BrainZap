import numpy as np
import pytest
import torch

from camera_geometry import (PointNetTiny, apply_h, block_matching, decompose_projection, depth_from_disparity,
                             distort, dlt_homography, dlt_projection, eight_point, epipolar_distance,
                             fundamental_from_cameras, intrinsics, project, projection_matrix, random_dot_stereo,
                             ransac_homography, render_ray, reprojection_error, rot_xyz, sample_shape, skew,
                             triangulate, undistort)

rng = np.random.default_rng(0)
K = intrinsics(700, 300, 200)
R = rot_xyz(5, 15, -10)
t = np.array([0.2, 0.1, 6.0])
P = projection_matrix(K, R, t)
X = rng.uniform(-1, 1, (25, 3))
x = project(P, X)


def test_rotation_is_orthonormal_and_projection_matches_formula():
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
    Xc = X @ R.T + t
    assert np.allclose(x, Xc[:, :2] / Xc[:, 2:] * 700 + [300, 200])


def test_undistort_inverts_distort():
    xn = rng.uniform(-0.4, 0.4, (20, 2))
    assert np.allclose(undistort(distort(xn, -0.2, 0.05), -0.2, 0.05), xn, atol=1e-10)


def test_dlt_calibration_recovers_camera_exactly():
    Ke, Re, te = decompose_projection(dlt_projection(X, x))
    assert np.allclose(Ke, K) and np.allclose(Re, R) and np.allclose(te, t)
    assert reprojection_error(dlt_projection(X, x), X, x) < 1e-8


def test_homography_and_ransac():
    H = np.array([[0.9, -0.1, 20], [0.05, 1.05, 3], [2e-4, -1e-4, 1]])
    src = rng.uniform(0, 400, (40, 2))
    dst = apply_h(H, src)
    assert np.allclose(dlt_homography(src, dst), H, atol=1e-8)
    dst_bad = dst.copy()
    dst_bad[:10] += 100
    Hr, inl = ransac_homography(src, dst_bad)
    assert inl.sum() == 30 and not inl[:10].any()
    assert np.allclose(Hr, H, atol=1e-6)


def test_fundamental_matrix_and_triangulation():
    R2, t2 = rot_xyz(0, -8, 0) @ R, t + np.array([0.8, 0, 0])
    P2 = projection_matrix(K, R2, t2)
    x2 = project(P2, X)
    F = fundamental_from_cameras(K, R, t, K, R2, t2)
    assert epipolar_distance(F, x, x2).max() < 1e-8
    Fe = eight_point(x, x2)
    assert np.linalg.matrix_rank(Fe, 1e-8) == 2 and epipolar_distance(Fe, x, x2).max() < 1e-6
    assert np.allclose(triangulate(P, P2, x, x2), X, atol=1e-8)


def test_skew_is_cross_product():
    a, b = rng.normal(size=3), rng.normal(size=3)
    assert np.allclose(skew(a) @ b, np.cross(a, b))


def test_stereo_recovers_disparity_and_depth():
    left, right, D = random_dot_stereo(seed=1)
    d = block_matching(left, right, half=3)
    assert (d == D)[:, 12:].mean() > 0.85
    assert depth_from_disparity(np.array([4.0]), 500, 0.2)[0] == pytest.approx(25.0)


def test_pointnet_is_permutation_invariant():
    torch.manual_seed(0)
    net = PointNetTiny()
    pts = torch.tensor(np.stack([sample_shape("cube", 64, rng) for _ in range(3)]), dtype=torch.float32)
    assert torch.allclose(net(pts), net(pts[:, torch.randperm(64)]), atol=1e-6)


def test_render_ray_weights():
    c, w, T = render_ray(np.array([0.0, 100.0, 0.0]), np.eye(3), np.ones(3))
    assert np.allclose(w, [0, 1, 0]) and np.allclose(c, [0, 1, 0]) and T == pytest.approx(0)
    c, w, T = render_ray(np.zeros(3), np.eye(3), np.ones(3))
    assert np.allclose(w, 0) and T == 1.0
