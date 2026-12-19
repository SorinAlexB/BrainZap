# Exercises: 10.11 Camera geometry and 3-D vision

Solutions are in [`solutions/camera_geometry_solutions.py`](solutions/camera_geometry_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: focal length from field of view.** A phone camera's datasheet gives a horizontal field of view of 60 degrees at 1920 pixels wide. Write `focal_from_fov(width_px, fov_deg)` that returns f in pixels, and check that a 90-degree lens on a 640-pixel image has f = 320.
2. **Easy: how many RANSAC rounds.** Write `ransac_rounds(inlier_fraction, sample_size, success=0.99)`. Compare a homography (4 points) with a fundamental matrix (8 points) at 50% inliers, and explain in the docstring why minimal sample size matters so much.
3. **Medium: from fundamental to essential.** Write `essential_from_fundamental(F, K1, K2)` that returns E = K2ᵀ F K1 scaled to unit largest singular value, and verify on two synthetic cameras that its singular values are (1, 1, 0). Explain why.
4. **Medium: stereo depth error.** Write `depth_error(Z, f, B, disparity_error=1.0)` from the derivative of Z = f B / d. How much does the error grow when the distance doubles? What baseline would you need to keep a 1-pixel error below 10 cm at 20 m with f = 800?
5. **Hard: panoramas.** Show that a camera rotating about its centre sees x' ~ K R K⁻¹ x for every point, whatever its depth. Write `homography_from_rotation(K, R)`, and test it by projecting points at depths from 3 to 30 through a fixed and a rotated camera. Then recover the same H with `dlt_homography`.
6. **Hard: depth maps from NeRF.** Write `expected_depth(sigmas, depths, deltas)` that composites the sample depths with the rendering weights of step 7, and check that a single opaque sample returns its own depth.
