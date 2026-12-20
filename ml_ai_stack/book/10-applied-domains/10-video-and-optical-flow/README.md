# 10.10 Video and optical flow

> Track: **Deep** · Time: ~85 min · Prerequisites: [10.8 Image processing fundamentals](../08-image-processing-fundamentals/README.md), [9.1 Convolutional networks](../../09-architectures/01-convolutional-networks/README.md), [2.10 Partial derivatives and gradients](../../02-math-foundations/10-partial-derivatives-and-gradients/README.md)
>
> You will be able to: estimate the size and cost of video data, detect motion by frame differencing and background subtraction, derive and implement Lucas-Kanade and Horn-Schunck optical flow and explain the aperture problem, recover large motions coarse to fine, and show why a video classifier must model time with 3-D or (2+1)-D convolutions.

**Origin.** Optical flow as an estimation problem from the brightness-constancy equation dates to [Horn and Schunck 1981](#references), who added a global smoothness term, and [Lucas and Kanade 1981](#references), who solved it in local windows; the coarse-to-fine pyramid version is described in [Bouguet 2000](#references). Learning video directly with 3-D convolutions became practical with C3D ([Tran et al. 2015](#references)) and I3D ([Carreira and Zisserman 2017](#references)); factorising each 3-D convolution into a spatial and a temporal one is the (2+1)-D design of [Tran et al. 2018](#references). Tracking objects across frames is in [10.2](../02-detection-and-segmentation/README.md).

## Why this matters

Video is the largest kind of data most systems handle: security cameras, sports, medical endoscopy, robots, autonomous driving, user uploads. It is expensive (a minute of 1080p RGB at 30 frames per second is about 11 GB uncompressed), it is redundant (neighbouring frames are nearly identical), and its key information, motion, is invisible in any single frame. A model that looks at frames one at a time cannot tell a door opening from a door closing. This chapter gives you the classical tool for measuring motion, optical flow, and the architectural choice that lets a network see it.

## Intuition

Between two frames, every visible point moves a little. The arrow from where a point was to where it is now, for every pixel, is the **optical flow** field. If brightness is carried along with the point, the change you see at a fixed pixel is explained by the motion and the image gradient: a bright edge moving right makes the pixels just right of it brighter.

```mermaid
flowchart TD
  start([Two frames]):::client --> small{"Motion under<br/>about a pixel?"}
  small -->|"yes"| tex{"Texture in two directions<br/>in the window?"}
  small -->|"no"| pyr[Coarse to fine: estimate on a<br/>downsampled pyramid, refine]:::service
  pyr --> tex
  tex -->|"yes"| lk[Lucas-Kanade: solve a 2 x 2 system<br/>per window, iterate]:::service
  tex -->|"no: flat or a straight edge"| ap[Aperture problem: only the motion<br/>across the edge is known]:::risk
  ap -->|"borrow from neighbours"| hs[Horn-Schunck: global smoothness]:::service
  lk --> flow[(Flow field u, v)]:::data
  hs --> flow
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

The two questions on the left decide which method works: is the motion small enough for a linear approximation, and does the local window contain enough texture to pin the motion down.

## The idea, precisely

**Video as a tensor.** A clip is a tensor of shape T × H × W × C (time, height, width, channels); deep learning libraries use B × C × T × H × W. At f frames per second, a clip of s seconds has T = f·s frames. Most models sample a few frames: *uniform* sampling spreads them over the clip; *dense* sampling takes consecutive frames from one part.

**Motion detection.** The frame difference |F_t − F_{t−1}| > τ marks pixels that changed. A running background B_t = (1 − α) B_{t−1} + α F_t averages the recent past; |F_t − B_t| > τ marks foreground. α sets how fast the background adapts: too slow and lighting changes become "motion", too fast and a slowly moving object is absorbed into the background.

**Brightness constancy.** Suppose a point at (x, y) moves by (u, v) between frames and keeps its brightness: I(x + u, y + v, t + 1) = I(x, y, t). A first-order Taylor expansion gives the **optical flow constraint**

```text
Ix · u + Iy · v + It = 0
```

with Ix, Iy the spatial derivatives and It the temporal difference. One equation, two unknowns: at a single pixel only the component of the flow along the gradient is determined. That is the **aperture problem**: through a small hole, a moving straight edge looks the same whatever its motion along the edge.

**Lucas-Kanade.** Assume the flow is constant in a window around each pixel (weights w from a Gaussian) and solve the constraint in the least-squares sense:

```text
[ Σw Ix²    Σw Ix Iy ] [u]     [ Σw Ix It ]
[ Σw Ix Iy  Σw Iy²   ] [v] = − [ Σw Iy It ]
```

The matrix is the structure tensor of the Harris detector ([10.8](../08-image-processing-fundamentals/README.md)). When its smaller eigenvalue is near zero (a flat patch or a straight edge), the system is singular and the flow cannot be recovered locally. The Taylor step is only accurate for motions of a fraction of a pixel; *iterating* (warp the second frame back by the current estimate and solve for the remainder) fixes the bias, and a *pyramid* (estimate on half-resolution images where motions are halved, then refine at full resolution) handles motions of several pixels.

**Horn-Schunck.** Instead of local windows, find one smooth field for the whole image:

```text
E(u, v) = Σ (Ix u + Iy v + It)² + α² Σ (|∇u|² + |∇v|²)
```

Setting the derivatives to zero gives the update u ← ū − Ix (Ix ū + Iy v̄ + It) / (α² + Ix² + Iy²) (and the same for v), where ū is a local average of u. Smoothness fills in flow where the data cannot, at the price of blurring motion boundaries; α sets the balance.

**Endpoint error.** Flow is scored by the mean Euclidean distance between estimated and true vectors, EPE = mean √((u − u*)² + (v − v*)²).

**Seeing time in a network.** A 2-D CNN applied to each frame and averaged over time (*late fusion*) is invariant to the order of the frames, so it cannot detect direction of motion. A 3-D convolution has kernels of size k_t × k_h × k_w that span several frames and can respond to change. A (2+1)-D block replaces a 3 × 3 × 3 kernel with a 1 × 3 × 3 spatial convolution, a non-linearity, and a 3 × 1 × 1 temporal convolution: fewer parameters for the same receptive field, and an extra non-linearity.

## Build it

The code is in [`src/video_flow.py`](src/video_flow.py).

### Step 1: what video costs

```python
import numpy as np
import torch
from video_flow import *

torch.set_num_threads(1)
for name, (h, w, fps) in {"1080p": (1080, 1920, 30), "720p": (720, 1280, 30), "224 x 224, 8 frames/clip": (224, 224, 8)}.items():
    per_second = h * w * 3 * fps
    print(f"{name:26s} {per_second / 1e6:8.1f} MB per second uncompressed, {per_second * 60 / 1e9:6.2f} GB per minute")
frames = 30 * 10
print("frames in 10 s at 30 fps:", frames, "| uniform 8-frame sample:", np.linspace(0, frames - 1, 8).round().astype(int).tolist())
```

Expected output:

```text
1080p                         186.6 MB per second uncompressed,  11.20 GB per minute
720p                           82.9 MB per second uncompressed,   4.98 GB per minute
224 x 224, 8 frames/clip        1.2 MB per second uncompressed,   0.07 GB per minute
frames in 10 s at 30 fps: 300 | uniform 8-frame sample: [0, 43, 85, 128, 171, 214, 256, 299]
```

Uncompressed video is enormous, which is why datasets are stored compressed and models see a handful of small frames per clip. Uniform sampling covers the whole clip but skips most of the motion between samples; dense sampling sees motion in detail over a short window.

### Step 2: detect motion

A bright square moves across a static textured background with sensor noise. We compare frame differencing with a running-average background against the true mask of the square.

```python
vid, masks = moving_square_scene()
t = 12
diff = frame_difference(vid[t - 1], vid[t], thresh=0.15)
print("frame difference:     precision %.2f recall %.2f" % precision_recall(diff, masks[t]))
for alpha in (0.02, 0.2, 0.6):
    B = running_background(vid, alpha)
    fg = np.abs(vid[t] - B[t - 1]) > 0.15
    print(f"background, alpha {alpha:4.2f}: precision %.2f recall %.2f" % precision_recall(fg, masks[t]))
median_bg = np.median(vid, axis=0)
print("median background:    precision %.2f recall %.2f" % precision_recall(np.abs(vid[t] - median_bg) > 0.15, masks[t]))
```

Expected output:

```text
frame difference:     precision 0.50 recall 0.25
background, alpha 0.02: precision 0.49 recall 1.00
background, alpha 0.20: precision 0.44 recall 1.00
background, alpha 0.60: precision 0.46 recall 0.50
median background:    precision 1.00 recall 1.00
```

Frame differencing sees only the leading and trailing edges of the square (where it arrived and where it left), so its recall is low and half of what it flags is the place the square just vacated. The running background starts from the first frame, which already contains the square. With a small α that first position fades so slowly that it is still flagged at frame 12, a ghost, which halves the precision; with a large α the background has absorbed the square's own recent positions, which overlap where it is now, and recall drops to a half. The median over all frames is a clean background, because the square covers each pixel in only a few frames, and it finds the object exactly. That is the usual offline choice, and the reason to initialise a running background on an empty scene.

### Step 3: Lucas-Kanade on a known motion, and the aperture problem

We move a smooth random texture by a known sub-pixel shift and estimate it. Then we try the same on an image that is only a vertical edge.

```python
I0 = smooth_texture(64, seed=0)
for (u0, v0) in ((0.5, 0.25), (1.0, -0.5)):
    U, V = np.full_like(I0, u0), np.full_like(I0, v0)
    I1 = warp_by_flow(I0, U, V)
    errs = [endpoint_error(*iterative_lk(I0, I1, iters=k, sigma=4.0), U, V) for k in (1, 5, 20)]
    print(f"true ({u0}, {v0}): EPE after 1, 5, 20 warp-and-solve rounds: " + ", ".join(f"{e:.3f}" for e in errs))
edge = np.tile(np.clip(np.linspace(-3, 3, 64), 0, 1), (64, 1))       # brightness changes only with x
moved = warp_by_flow(edge, np.full_like(edge, 0.5), np.full_like(edge, 0.5))
u, v, lam = lucas_kanade(edge, moved)
_, _, lam_tex = lucas_kanade(I0, I1)
print(f"smallest eigenvalue: texture {np.median(lam_tex):.2e}, straight edge {np.median(lam[:, 25:40]):.2e}")
uh, vh = horn_schunck(edge, moved, alpha=0.1)
print(f"edge moved by (0.5, 0.5): Horn-Schunck recovers u {np.median(uh[:, 25:40]):.3f}, v {np.median(vh[:, 25:40]):.3f}")
```

Expected output:

```text
true (0.5, 0.25): EPE after 1, 5, 20 warp-and-solve rounds: 0.149, 0.027, 0.010
true (1.0, -0.5): EPE after 1, 5, 20 warp-and-solve rounds: 0.305, 0.062, 0.026
smallest eigenvalue: texture 6.56e-04, straight edge 0.00e+00
edge moved by (0.5, 0.5): Horn-Schunck recovers u 0.500, v -0.000
```

One linearised step is off by a third of the motion, because the Taylor approximation is only exact for tiny shifts. Each round of warping the second frame back by the current estimate and solving for what is left shrinks the error, to a few hundredths of a pixel after 20 rounds. On the vertical edge the structure tensor's smaller eigenvalue is essentially zero: the system has no unique solution. Horn-Schunck still returns an answer, but only the horizontal motion (across the edge) is right; the vertical motion along the edge is invisible, so it comes out as zero. No algorithm can recover it from these two frames.

### Step 4: Horn-Schunck and its smoothness weight

```python
U, V = np.full_like(I0, 1.0), np.full_like(I0, -0.5)
I1 = warp_by_flow(I0, U, V)
for alpha in (0.03, 0.1, 0.3, 1.0):
    uh, vh = horn_schunck(I0, I1, alpha=alpha, iters=200)
    print(f"alpha {alpha:4.2f}: EPE {endpoint_error(uh, vh, U, V):.3f}")
```

Expected output:

```text
alpha 0.03: EPE 0.156
alpha 0.10: EPE 0.138
alpha 0.30: EPE 0.069
alpha 1.00: EPE 0.806
```

A larger α trusts smoothness more than the noisy per-pixel constraint, which helps here because the true flow is constant. Too large and the iterations (a fixed number here) have not yet propagated the flow far enough from where the data is strong; on real scenes too much smoothing also smears the flow across the boundary between objects that move differently.

### Step 5: large motions, coarse to fine

```python
for (u0, v0) in ((3.0, 2.0), (6.0, -4.0)):
    U, V = np.full_like(I0, u0), np.full_like(I0, v0)
    I1 = warp_by_flow(I0, U, V)
    u1, v1 = iterative_lk(I0, I1, iters=5)
    up, vp = pyramid_lk(I0, I1, levels=3)
    print(f"true ({u0}, {v0}): single scale EPE {endpoint_error(u1, v1, U, V):.3f}, pyramid EPE {endpoint_error(up, vp, U, V):.3f}")
U, V = rotation_flow(64, 4)
I1 = warp_by_flow(I0, U, V)
up, vp = pyramid_lk(I0, I1, levels=3)
print(f"rotation by 4 degrees (up to {np.hypot(U, V).max():.1f} px): pyramid EPE {endpoint_error(up, vp, U, V):.3f}")
```

Expected output:

```text
true (3.0, 2.0): single scale EPE 0.817, pyramid EPE 0.067
true (6.0, -4.0): single scale EPE 7.067, pyramid EPE 0.558
rotation by 4 degrees (up to 3.1 px): pyramid EPE 0.104
```

At one scale, a motion of several pixels is beyond the reach of the linearisation and the iterations converge to a wrong local answer. On a three-level pyramid the coarsest level sees the motion quartered, small enough to estimate, and each finer level only corrects the remainder. The pyramid also handles a rotation, where the flow differs at every pixel.

### Step 6: a network that cannot see time, and two that can

Each clip shows one digit moving one pixel per frame, right, left, down or up, for 6 frames. The task is to name the direction. Every frame on its own is just a digit somewhere in the frame.

```python
xtr, dir_tr, digit_tr = moving_digit_clips(2000, seed=0)
xte, dir_te, digit_te = moving_digit_clips(500, seed=1)
print("clip tensor", tuple(xtr.shape), "(batch, channels, time, height, width)")
for cls in (FrameAverage, C3D, R2Plus1D):
    m = fit_video(cls(), xtr, dir_tr, epochs=8)
    print(f"{cls.__name__:12s} {n_params(m):6d} parameters   direction accuracy {video_accuracy(m, xte, dir_te):.3f}")
shuffled = xte[:, :, torch.randperm(6, generator=torch.Generator().manual_seed(0))]
c3d = fit_video(C3D(), xtr, dir_tr, epochs=8)
print(f"C3D on the same clips with frames shuffled: {video_accuracy(c3d, shuffled, dir_te):.3f}")
fa_digit = fit_video(FrameAverage(10), xtr, digit_tr, epochs=15)
print(f"FrameAverage asked which digit it is: {video_accuracy(fa_digit, xte, digit_te):.3f}")
```

Expected output:

```text
clip tensor (2000, 1, 6, 16, 16) (batch, channels, time, height, width)
FrameAverage   4932 parameters   direction accuracy 0.276
C3D           14436 parameters   direction accuracy 1.000
R2Plus1D       6660 parameters   direction accuracy 1.000
C3D on the same clips with frames shuffled: 0.300
FrameAverage asked which digit it is: 0.718
```

The frame-averaging network is at chance (0.25) on direction: averaging over time throws away the order of the frames, and the order is the whole signal. The same network learns which digit is shown, because appearance is in every frame. The 3-D and (2+1)-D networks see the change between frames and solve the direction task; shuffle the frames and the 3-D network falls back towards chance, proof that it uses time. The (2+1)-D network does it with fewer parameters than the full 3-D one.

## Use it

PyTorch's `nn.Conv3d` is what our video networks use. By definition, a 3-D convolution with a kernel spanning k_t frames is the sum of k_t 2-D convolutions, one per frame offset. We check that against `nn.Conv2d`'s functional form.

```python
torch.manual_seed(0)
conv3 = torch.nn.Conv3d(1, 4, (3, 3, 3), padding=(0, 1, 1), bias=False)
x = torch.randn(2, 1, 6, 16, 16)
out3 = conv3(x)
out2 = sum(torch.nn.functional.conv2d(x[:, :, k:k + 4].transpose(1, 2).reshape(-1, 1, 16, 16),
                                      conv3.weight[:, :, k], padding=1).reshape(2, 4, 4, 16, 16).transpose(1, 2)
           for k in range(3))
print(f"Conv3d versus a sum of three Conv2d: max difference {(out3 - out2).abs().max().item():.1e}")
print("parameters of a 3x3x3 conv, 64 -> 64 channels:", 64 * 64 * 27,
      "| (2+1)-D with 144 middle channels:", 64 * 144 * 9 + 144 * 64 * 3)
```

Expected output:

```text
Conv3d versus a sum of three Conv2d: max difference 3.6e-07
parameters of a 3x3x3 conv, 64 -> 64 channels: 110592 | (2+1)-D with 144 middle channels: 110592
```

A 3-D convolution is therefore exactly a learned combination of 2-D filters over neighbouring frames. [Tran et al. 2018](#references) choose the number of middle channels of a (2+1)-D block so that it has the same parameter count as the 3-D one (144 here), and gain an extra non-linearity between the spatial and temporal parts.

For real videos, `torchvision.io` and the PyAV library decode files into tensors, `torchvision.models.video` has pretrained R3D, R(2+1)D, MViT and Swin3D networks, and OpenCV implements pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) and dense flow (`cv2.calcOpticalFlowFarneback`). Learned flow networks such as RAFT ([Teed and Deng 2020](#references)) are far more accurate than the classical methods on real scenes, and still start from the same constraint.

## Common mistakes

- **Treating frames as independent images.** A per-frame model averaged over time cannot see motion; in step 6 it was at chance on direction. Use temporal convolutions, attention over time, or optical flow as an input.
- **Estimating large motions at one scale.** Lucas-Kanade's linearisation holds for about a pixel. Use a pyramid, or downsample, for anything faster.
- **Trusting flow on flat regions and edges.** Check the smaller eigenvalue of the structure tensor and discard or down-weight flow where it is small.
- **Choosing the background rate blindly.** A fast-adapting background leaves ghost trails and absorbs slow objects; a slow one turns lighting changes into motion. Tune α on footage with the real conditions.
- **Reading too few or too many frames.** Uniform sampling of 8 frames from a long clip misses fast actions; dense sampling of a short window misses context. Match sampling to how long the action lasts.

## Summary

- Video is T × H × W × C and huge (about 11 GB per minute of uncompressed 1080p); models sample a few small frames.
- Frame differencing finds only edges of moving objects; a running background finds whole objects, with α trading adaptation for ghosting.
- Brightness constancy gives Ix u + Iy v + It = 0, one equation per pixel: the aperture problem. Lucas-Kanade solves it in windows with the structure tensor, iteration fixes the linearisation bias, and a pyramid handles motions of several pixels.
- Horn-Schunck adds global smoothness weighted by α, filling in flow where local data is ambiguous.
- Averaging a 2-D CNN over frames cannot see direction (0.25, chance); 3-D and (2+1)-D convolutions can, and shuffling frames breaks them.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Horn, B. K. P., Schunck, B. G. (1981). Determining optical flow. *Artificial Intelligence*, 17(1-3), 185-203. https://doi.org/10.1016/0004-3702(81)90024-2
- Lucas, B. D., Kanade, T. (1981). An iterative image registration technique with an application to stereo vision. *IJCAI 1981*, 674-679.
- Bouguet, J.-Y. (2000). Pyramidal implementation of the Lucas Kanade feature tracker. Intel Corporation, Microprocessor Research Labs.
- Tran, D., Bourdev, L., Fergus, R., Torresani, L., Paluri, M. (2015). Learning spatiotemporal features with 3D convolutional networks. *ICCV 2015*. https://arxiv.org/abs/1412.0767
- Carreira, J., Zisserman, A. (2017). Quo vadis, action recognition? A new model and the Kinetics dataset. *CVPR 2017*. https://arxiv.org/abs/1705.07750
- Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., Paluri, M. (2018). A closer look at spatiotemporal convolutions for action recognition. *CVPR 2018*. https://arxiv.org/abs/1711.11248
- Teed, Z., Deng, J. (2020). RAFT: recurrent all-pairs field transforms for optical flow. *ECCV 2020*. https://arxiv.org/abs/2003.12039
- Szeliski, R. (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer. Chapter 9 (motion estimation). https://szeliski.org/Book/
