# 10.11 Camera geometry and 3-D vision

> Track: **Deep** · Time: ~90 min · Prerequisites: [10.8 Image processing fundamentals](../08-image-processing-fundamentals/README.md), [2.8 Singular value decomposition](../../02-math-foundations/08-singular-value-decomposition/README.md), [9.1 Convolutional networks](../../09-architectures/01-convolutional-networks/README.md)
>
> You will be able to: project 3-D points through a pinhole camera with intrinsics and extrinsics, model and undo lens distortion, calibrate a camera with the direct linear transform and split the result into K, R and t, fit a homography robustly with RANSAC, estimate the fundamental matrix with the eight-point algorithm, triangulate points from two views, compute depth from a stereo pair, classify point clouds with an order-invariant network, and render a ray the way NeRF does.

**Origin.** Projective geometry for cameras was systematised in [Hartley and Zisserman 2004](#references), which is the standard reference for everything in steps 1 to 5. The eight-point algorithm is due to [Longuet-Higgins 1981](#references); [Hartley 1997](#references) showed that normalising the coordinates first makes it accurate. RANSAC is [Fischler and Bolles 1981](#references). Camera calibration from a planar pattern, the method most toolkits use, is [Zhang 2000](#references). Networks on raw point sets started with PointNet ([Qi et al. 2017](#references)), and neural radiance fields with [Mildenhall et al. 2020](#references). Feature matching, which produces the correspondences used here, is in [10.8](../08-image-processing-fundamentals/README.md) and [10.13](../13-metric-learning-and-retrieval/README.md).

## Why this matters

Every camera in a robot, a car, a phone AR app or a factory inspection line turns 3-D into 2-D, and many tasks need to undo that: how far away is the pedestrian, where is the table so the virtual object sits on it, which way did the drone move, how do two photos stitch into a panorama. Deep networks now do much of the perception, but they are trained and evaluated with these geometric models (depth labels come from stereo or lidar, pose labels from calibration), and when a learned depth or pose estimate is wrong, the geometry is how you find out. Getting a sign or a coordinate convention wrong here produces errors of metres, not percent.

## Intuition

A pinhole camera draws a straight line from each 3-D point through the centre of projection and records where it hits the image plane. Distance is lost: every point on that line lands on the same pixel. To get it back you need a second view (stereo, or a moving camera) or prior knowledge (a learned depth network, a known object size).

```mermaid
flowchart LR
  subgraph world["World (3-D)"]
    X[(Point X in<br/>world coordinates)]:::data
  end
  subgraph camera["Camera"]
    E[Extrinsics R, t:<br/>world to camera frame]:::service
    D[Divide by depth Z:<br/>perspective projection]:::service
    L[Lens distortion k1, k2]:::risk
    K[Intrinsics K:<br/>focal length, principal point]:::service
  end
  subgraph image["Image (2-D)"]
    x([Pixel u, v]):::client
  end
  X -->|"rotate and translate"| E
  E -->|"camera coordinates"| D
  D -->|"normalised x, y"| L
  L -->|"distorted x, y"| K
  K -->|"scale and shift"| x
  x -.->|"back-projection gives a ray,<br/>depth unknown"| X
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

The forward path from a 3-D point to a pixel is a fixed pipeline; the dashed return path shows why one image cannot give depth, and lens distortion is the non-linear step that breaks the clean matrix model if you forget it.

## The idea, precisely

**Homogeneous coordinates.** Write a 2-D point (u, v) as (u, v, 1) and treat (wu, wv, w) as the same point for any w ≠ 0. Projective maps then become matrix products, and the "divide by depth" is just normalising the last coordinate.

**The camera matrix.** A world point X goes to camera coordinates X_c = R X + t, then to normalised image coordinates (X_c / Z_c, Y_c / Z_c), then to pixels with the intrinsic matrix

```text
    [ f_x  s   c_x ]
K = [ 0    f_y c_y ]        x ~ K [R | t] X = P X
    [ 0    0   1   ]
```

f_x, f_y are focal lengths in pixels, (c_x, c_y) is the principal point and s is skew (almost always 0). P = K [R | t] is the 3 × 4 projection matrix: 11 degrees of freedom (12 entries up to scale).

**Lens distortion.** Real lenses bend straight lines. The common radial model moves a normalised point x to x (1 + k1 r² + k2 r⁴), r = |x|. It is applied between the perspective division and K, so it cannot be folded into P; calibration estimates k1, k2 and images are undistorted before linear geometry.

**Direct linear transform (DLT).** Each correspondence X ↔ (u, v) gives two equations linear in the 12 entries of P (from x × P X = 0). Stack them for n ≥ 6 points and take the right singular vector of the smallest singular value. RQ decomposition of the left 3 × 3 block of P recovers an upper-triangular K and a rotation R, and t = K⁻¹ p₄.

**Homography.** Points on a plane, or any scene seen by a camera that only rotates, map between two images by a 3 × 3 matrix H, x' ~ H x (8 degrees of freedom, 4 correspondences). DLT works the same way; **normalising** both point sets (zero mean, average distance √2) before solving is essential, because raw pixel coordinates make the equations badly conditioned. Real matches contain outliers, so fit with **RANSAC**: repeat "pick a minimal sample, fit, count inliers within τ pixels", keep the best, refit on its inliers. With inlier fraction w and sample size s, N = log(1 − p) / log(1 − wˢ) rounds find an all-inlier sample with probability p.

**Two views.** If cameras 1 and 2 see the same point at x₁ and x₂, then x₂ᵀ F x₁ = 0 for the **fundamental matrix** F (3 × 3, rank 2, 7 degrees of freedom). F x₁ is the *epipolar line* in image 2 on which x₂ must lie, so matching becomes a 1-D search. With known intrinsics, E = K₂ᵀ F K₁ = [t]ₓ R is the **essential matrix**, which contains the relative rotation and the direction of translation. The **eight-point algorithm** solves x₂ᵀ F x₁ = 0 linearly from ≥ 8 matches (normalised), then forces rank 2 by zeroing the smallest singular value.

**Triangulation.** Given P₁, P₂ and a match, each image gives two linear equations in X (u P₃ − P₁ and v P₃ − P₂, with Pᵢ the rows of P); solve the 4 × 4 system by SVD. The accuracy falls as the angle between the two rays shrinks: depth error grows like Z² / (f B) for baseline B.

**Stereo.** After *rectification* (rotating both images so epipolar lines are horizontal rows), a point at column x in the left image appears at x − d in the right. The **disparity** d gives depth Z = f B / d. Block matching finds d per pixel by comparing small windows along the row; it fails on textureless regions and at occlusions, which is where learned stereo networks earn their keep.

**Point clouds.** Lidar and depth cameras give unordered sets of 3-D points. A network for them must give the same answer for any order. PointNet applies one shared MLP to every point and then a **symmetric** pooling (max) over the points: any function of the form g(max_i h(x_i)) is permutation invariant.

**Neural radiance fields.** NeRF represents a scene as a function (position, direction) → (density σ, colour c), fitted to many posed images. A pixel's colour is computed by sampling points along its ray and compositing: α_i = 1 − exp(−σ_i δ_i), transmittance T_i = ∏_{j<i}(1 − α_j), colour = Σ T_i α_i c_i. Because every step is differentiable, the scene function can be trained by gradient descent on the photometric error. Gaussian splatting replaces the network with explicit 3-D Gaussians but keeps the same compositing.

## Build it

The code is in [`src/camera_geometry.py`](src/camera_geometry.py). All scenes are synthetic so that the true answer is known.

### Step 1: project points and undo lens distortion

A camera 5 units from a cloud of points, rotated a little.

```python
import numpy as np
import torch
from camera_geometry import *

rng = np.random.default_rng(0)
K = intrinsics(800, 320, 240)
R = rot_xyz(10, -20, 5)
t = np.array([0.1, -0.2, 5.0])
P = projection_matrix(K, R, t)
X = rng.uniform(-1, 1, (40, 3))
x = project(P, X)
print("pixel range u:", x[:, 0].min().round(1), "to", x[:, 0].max().round(1))
print("pixel range v:", x[:, 1].min().round(1), "to", x[:, 1].max().round(1))

Xc = X @ R.T + t
print("projection equals K (Xc / Zc):", np.allclose(x, (Xc[:, :2] / Xc[:, 2:]) * 800 + [320, 240]))

xn = Xc[:, :2] / Xc[:, 2:]
xd = distort(xn, k1=-0.3, k2=0.1)
shift = np.linalg.norm((xd - xn) * 800, axis=1)
print(f"barrel distortion moves points by up to {shift.max():.1f} px")
print(f"after undistortion the error is {np.abs(undistort(xd, -0.3, 0.1) - xn).max() * 800:.2e} px")
```

Expected output:

```text
pixel range u: 152.3 to 523.8
pixel range v: 74.0 to 412.4
projection equals K (Xc / Zc): True
barrel distortion moves points by up to 7.6 px
after undistortion the error is 2.78e-15 px
```

The matrix form and the explicit "rotate, divide by depth, scale" give the same pixels. Even mild distortion moves points near the edge by several pixels, which would ruin everything below; inverting it iteratively is exact to numerical precision.

### Step 2: calibrate a camera with DLT

We see 40 points with known 3-D positions and pixel noise of 0.5 px, and recover K, R and t.

```python
x_noisy = x + rng.normal(0, 0.5, x.shape)
P_hat = dlt_projection(X, x_noisy)
K_hat, R_hat, t_hat = decompose_projection(P_hat)
np.set_printoptions(precision=1, suppress=True)
print("K estimated:\n", K_hat)
print(f"largest rotation error: {np.abs(R_hat - R).max():.4f}")
print("t estimated:", t_hat.round(3))
print(f"reprojection error: {reprojection_error(P_hat, X, x_noisy):.3f} px")
print(f"with 6 points only: {reprojection_error(dlt_projection(X[:6], x_noisy[:6]), X, x_noisy):.2f} px on all 40")
```

Expected output:

```text
K estimated:
 [[790.8   1.5 325.1]
 [  0.  791.  245.6]
 [  0.    0.    1. ]]
largest rotation error: 0.0058
t estimated: [ 0.1 -0.2  4.9]
reprojection error: 0.617 px
with 6 points only: 1.73 px on all 40
```

With 40 points, the focal length is within about 1% and the reprojection error is below the noise level (0.71 px RMS for 0.5 px per coordinate). With the minimum of 6 points the solution fits those 6 exactly but generalises badly: calibration needs many well-spread points, which is why toolkits ask for 10 to 20 images of a checkerboard at different angles.

### Step 3: a homography, with and without RANSAC

60 matches between two views of a plane, of which 15 are wrong.

```python
H_true = np.array([[1.1, 0.05, 10], [0.02, 0.95, -5], [1e-4, 2e-4, 1]])
src = rng.uniform(0, 500, (60, 2))
dst = apply_h(H_true, src) + rng.normal(0, 0.5, (60, 2))
dst[:15] = rng.uniform(0, 500, (15, 2))
good = np.arange(60) >= 15

def transfer_error(H):
    return np.linalg.norm(apply_h(H, src[good]) - apply_h(H_true, src[good]), axis=1).mean()

print(f"DLT on all matches:        {transfer_error(dlt_homography(src, dst)):.2f} px")
H_r, inliers = ransac_homography(src, dst)
print(f"RANSAC:                    {transfer_error(H_r):.2f} px, inliers {inliers.sum()} (true 45),",
      "false inliers", int((inliers & ~good).sum()))
clean_src, clean_dst = src[good], dst[good]
print(f"clean matches, normalised:   {transfer_error(dlt_homography(clean_src, clean_dst)):.3f} px")
print(f"clean matches, unnormalised: {transfer_error(dlt_homography(clean_src, clean_dst, normalise=False)):.3f} px")
for w in (0.9, 0.75, 0.5, 0.25):
    print(f"inlier fraction {w}: {np.log(1 - 0.99) / np.log(1 - w ** 4):6.0f} rounds for 99% success")
```

Expected output:

```text
DLT on all matches:        80.79 px
RANSAC:                    0.12 px, inliers 44 (true 45), false inliers 0
clean matches, normalised:   0.090 px
clean matches, unnormalised: 0.176 px
inlier fraction 0.9:      4 rounds for 99% success
inlier fraction 0.75:     12 rounds for 99% success
inlier fraction 0.5:     71 rounds for 99% success
inlier fraction 0.25:   1177 rounds for 99% success
```

A quarter of bad matches pulls least squares off by tens of pixels; RANSAC keeps 44 of the 45 good matches, no bad ones, and is accurate to a fraction of a pixel. Normalising the coordinates halves the error even on these modest 500-pixel images; at higher resolutions the gap grows, and it costs nothing. The round count explodes as the inlier fraction drops, which is why matching quality ([10.13](../13-metric-learning-and-retrieval/README.md)) matters so much.

### Step 4: two views, the fundamental matrix and triangulation

A second camera one unit to the side and rotated 10 degrees.

```python
R2 = rot_xyz(0, 10, 0) @ R
t2 = t + np.array([-1.0, 0, 0.2])
P2 = projection_matrix(K, R2, t2)
x2 = project(P2, X)
F = fundamental_from_cameras(K, R, t, K, R2, t2)
print(f"true F: max epipolar distance {epipolar_distance(F, x, x2).max():.1e} px, rank {np.linalg.matrix_rank(F, 1e-8)}")

n1 = x + rng.normal(0, 0.5, x.shape)
n2 = x2 + rng.normal(0, 0.5, x.shape)
F_hat = eight_point(n1, n2)
print(f"eight-point: mean epipolar distance {epipolar_distance(F_hat, x, x2).mean():.2f} px,",
      f"rank {np.linalg.matrix_rank(F_hat, 1e-8)}")

X_hat = triangulate(P, P2, n1, n2)
print(f"triangulation: mean 3-D error {np.abs(X_hat - X).mean():.4f} units")
for shift in (1.0, 0.3, 0.1, 0.03):
    t3 = t + np.array([-shift, 0, 0])
    P3 = projection_matrix(K, R, t3)
    n3 = project(P3, X) + rng.normal(0, 0.5, x.shape)
    print(f"baseline {shift:4}: mean 3-D error {np.abs(triangulate(P, P3, n1, n3) - X).mean():.3f}")
```

Expected output:

```text
true F: max epipolar distance 1.4e-13 px, rank 2
eight-point: mean epipolar distance 0.30 px, rank 2
triangulation: mean 3-D error 0.0052 units
baseline  1.0: mean 3-D error 0.009
baseline  0.3: mean 3-D error 0.032
baseline  0.1: mean 3-D error 0.083
baseline 0.03: mean 3-D error 0.469
```

The true F puts every match exactly on its epipolar line and has rank 2. The eight-point estimate from noisy points keeps matches within a fraction of a pixel of their lines. Triangulation error grows sharply as the baseline shrinks: with two cameras 3 cm apart looking at points 5 m away, half a pixel of noise is a large error in depth.

### Step 5: depth from a stereo pair

A random-dot pair with sensor noise: the background has disparity 2 and a central square disparity 8. We score pixels near a depth boundary separately from the rest.

```python
from scipy.ndimage import binary_dilation
left, right, D = random_dot_stereo(noise=0.3)
jumps = (np.abs(np.diff(D, axis=0, prepend=D[:1])) + np.abs(np.diff(D, axis=1, prepend=D[:, :1]))) > 0
near = binary_dilation(jumps, iterations=4)
valid = np.zeros_like(near)
valid[:, 12:] = True
for half in (0, 1, 3, 6):
    d = block_matching(left, right, max_disp=12, half=half)
    print(f"window {2 * half + 1:2}x{2 * half + 1:<2}: correct away from edges {(d == D)[valid & ~near].mean():.3f},",
          f"near depth edges {(d == D)[valid & near].mean():.3f}")
d = block_matching(left, right, max_disp=12, half=3)
Z = depth_from_disparity(d, f=800, baseline=0.1)
print("depth at the square:", Z[24, 32], " background:", Z[5, 40])
print("depth for disparity 8 vs 7:", 800 * 0.1 / 8, "vs", round(800 * 0.1 / 7, 2))
```

Expected output:

```text
window  1x1 : correct away from edges 0.106, near depth edges 0.107
window  3x3 : correct away from edges 0.397, near depth edges 0.352
window  7x7 : correct away from edges 0.923, near depth edges 0.630
window 13x13: correct away from edges 0.994, near depth edges 0.709
depth at the square: 10.0  background: 40.0
depth for disparity 8 vs 7: 10.0 vs 11.43
```

With noise, a single pixel matches the wrong column most of the time. Larger windows average the noise away and get almost every interior pixel right, but near the boundary of the square a window straddles two depths and the accuracy stalls: the classic trade-off that semi-global matching and learned stereo networks address. One pixel of disparity is 1.4 m at this depth, so stereo is precise near the camera and coarse far away.

### Step 6: a network that ignores the order of points

Classify point clouds of spheres, cubes and cylinders, each randomly rotated.

```python
torch.manual_seed(0)
def make_set(n, seed):
    r = np.random.default_rng(seed)
    kinds = ["sphere", "cube", "cylinder"]
    y = r.integers(0, 3, n)
    pts = np.stack([sample_shape(kinds[k], 128, r) for k in y])
    return torch.tensor(pts, dtype=torch.float32), torch.tensor(y)

Xtr, ytr = make_set(600, 1)
Xte, yte = make_set(300, 2)
net = PointNetTiny()
opt = torch.optim.Adam(net.parameters(), 3e-3)
for epoch in range(30):
    for i in range(0, 600, 50):
        loss = torch.nn.functional.cross_entropy(net(Xtr[i:i + 50]), ytr[i:i + 50])
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    acc = (net(Xte).argmax(1) == yte).float().mean().item()
    perm = Xte[:, torch.randperm(128)]
    same = torch.allclose(net(Xte), net(perm), atol=1e-5)
print(f"test accuracy {acc:.3f}; output unchanged when points are shuffled: {same}")
```

Expected output:

```text
test accuracy 1.000; output unchanged when points are shuffled: True
```

The max over points makes the output identical for any ordering, and the shared per-point MLP learns surface features (flat faces, curvature) that separate the three shapes.

### Step 7: render a ray like NeRF

Five samples along a ray; a solid surface at samples 3 and 4.

```python
sig = np.array([0.0, 0.0, 5.0, 5.0, 0.0])
cols = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1.0]])
np.set_printoptions(precision=3, suppress=True)
c, w, left_over = render_ray(sig, cols, np.full(5, 0.5))
print("weights:", w, " colour:", c, f" transmittance left {left_over:.4f}")
c, w, _ = render_ray(np.array([0.0, 0.0, 0.5, 0.5, 0.0]), cols, np.full(5, 0.5))
print("thin fog weights:", w, " colour:", c)
```

Expected output:

```text
weights: [0.    0.    0.918 0.075 0.   ]  colour: [0.075 0.075 0.918]  transmittance left 0.0067
thin fog weights: [0.    0.    0.221 0.172 0.   ]  colour: [0.172 0.172 0.221]
```

A dense sample takes almost all the weight and hides everything behind it; a thin medium spreads weight along the ray and leaves the rest of the light unaccounted for (the background). The same weights, applied to sample depths instead of colours, give a depth map.

## Use it

OpenCV implements all of this: `cv2.calibrateCamera`, `cv2.findHomography(src, dst, cv2.RANSAC, 2.0)`, `cv2.findFundamentalMat`, `cv2.triangulatePoints` and `cv2.StereoSGBM_create`. It is not a dependency of this book, so the check below verifies our estimators the way a library's tests would: given exact correspondences, DLT must return the true homography and a camera that reprojects perfectly.

```python
H_clean = dlt_homography(src[good], apply_h(H_true, src[good]))
print("homography from exact matches equals the truth:", np.allclose(H_clean, H_true, atol=1e-8))
P_clean = dlt_projection(X, x)
print("camera from exact points reprojects exactly:", reprojection_error(P_clean, X, x) < 1e-8)
K_c, R_c, t_c = decompose_projection(P_clean)
print("and decomposes into the true K, R, t:", np.allclose(K_c, K) and np.allclose(R_c, R) and np.allclose(t_c, t))
```

Expected output:

```text
homography from exact matches equals the truth: True
camera from exact points reprojects exactly: True
and decomposes into the true K, R, t: True
```

In practice: calibrate with a checkerboard (`cv2.findChessboardCorners` then `calibrateCamera`), undistort, match features, run RANSAC, and refine everything jointly with *bundle adjustment*, a non-linear least-squares fit of all cameras and points to minimise reprojection error (COLMAP does this for whole photo collections). For depth from a single image, learned monocular depth networks give relative depth that a few known distances can scale.

## Common mistakes

- **Mixing conventions.** OpenCV's camera looks along +Z with y down; OpenGL looks along −Z with y up; some datasets store camera-to-world, others world-to-camera. A sign error gives a scene that is mirrored or behind the camera. Check by projecting a known point.
- **Skipping normalisation in DLT and the eight-point algorithm.** With pixel coordinates in the thousands the linear system is badly conditioned and results are much worse.
- **Least squares on matches with outliers.** One wrong match can dominate; always use RANSAC or a robust loss.
- **Forgetting distortion.** Wide-angle and phone lenses move edge points by tens of pixels. Undistort before any linear geometry.
- **Triangulating with a tiny baseline.** Depth error grows as Z² / (f B). Check the angle between rays before trusting a point.
- **Assuming a point network is order-invariant without a symmetric pooling.** Flattening the points into a vector makes the model depend on their order.

## Summary

- A pinhole camera is x ~ K [R | t] X: extrinsics move the world into the camera, division by depth projects, K converts to pixels, and radial distortion sits between the last two.
- DLT estimates P (6+ points) or a homography (4+ points) as the null vector of a linear system; normalise first, and use RANSAC against outliers.
- Two views are related by x₂ᵀ F x₁ = 0; the eight-point algorithm estimates F, and triangulation recovers 3-D points with error that grows as the baseline shrinks.
- Rectified stereo gives depth Z = f B / d; block matching trades ambiguity (small windows) against blurred boundaries (large ones).
- PointNet is permutation invariant through a shared MLP and max pooling; NeRF renders by alpha-compositing densities and colours along each ray.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hartley, R., Zisserman, A. (2004). *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press.
- Longuet-Higgins, H. C. (1981). A computer algorithm for reconstructing a scene from two projections. *Nature*, 293, 133-135. https://doi.org/10.1038/293133a0
- Hartley, R. (1997). In defense of the eight-point algorithm. *IEEE TPAMI*, 19(6), 580-593. https://doi.org/10.1109/34.601246
- Fischler, M. A., Bolles, R. C. (1981). Random sample consensus. *Communications of the ACM*, 24(6), 381-395. https://doi.org/10.1145/358669.358692
- Zhang, Z. (2000). A flexible new technique for camera calibration. *IEEE TPAMI*, 22(11), 1330-1334. https://doi.org/10.1109/34.888718
- Qi, C. R., Su, H., Mo, K., Guibas, L. J. (2017). PointNet: deep learning on point sets for 3D classification and segmentation. *CVPR 2017*. https://arxiv.org/abs/1612.00593
- Mildenhall, B., Srinivasan, P. P., Tancik, M., Barron, J. T., Ramamoorthi, R., Ng, R. (2020). NeRF: representing scenes as neural radiance fields for view synthesis. *ECCV 2020*. https://arxiv.org/abs/2003.08934
- Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G. (2023). 3D Gaussian splatting for real-time radiance field rendering. *ACM TOG*, 42(4). https://arxiv.org/abs/2308.04079
- Schönberger, J. L., Frahm, J.-M. (2016). Structure-from-motion revisited (COLMAP). *CVPR 2016*.
- Szeliski, R. (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer. Chapters 2, 11 and 12. https://szeliski.org/Book/
