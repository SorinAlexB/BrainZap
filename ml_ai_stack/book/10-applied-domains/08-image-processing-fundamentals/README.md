# 10.8 Image processing fundamentals

> Track: **Core** · Time: ~80 min · Prerequisites: [9.1 Convolutional networks](../../09-architectures/01-convolutional-networks/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md), [2.3 Matrices and linear maps](../../02-math-foundations/03-matrices-and-linear-maps/README.md)
>
> You will be able to: treat an image as an array and convert between colour spaces, equalise a histogram, blur, sharpen and denoise with separable filters, find edges with Sobel and Canny and corners with Harris, rotate an image without holes using inverse mapping and bilinear interpolation, clean a binary mask with morphology, and show that a convolutional layer can learn a classical filter from data.

**Origin.** The 3 × 3 gradient operator was presented by Sobel and Feldman in 1968 and published later in [Duda and Hart 1973](#references). The edge detector with non-maximum suppression and hysteresis is [Canny 1986](#references). The corner detector is [Harris and Stephens 1988](#references). Histogram equalisation and the rest of this chapter's point operations are standard material in [Gonzalez and Woods 2018](#references) and [Szeliski 2022](#references), and the BT.601 luma weights come from the ITU recommendation of that name ([ITU-R 2011](#references)).

## Why this matters

A neural network only ever sees the array you hand it. If the colour channels are in the wrong order, the values in the wrong range, the image resized with the wrong interpolation, or the augmentation rotated it with holes in the corners, the model learns from something you did not intend, and nothing crashes. Classical image processing is also still the fastest and most reliable tool for many production jobs: deskewing a scanned page, finding a part's edges on a conveyor belt, measuring a blur score to reject bad photos, or cleaning a segmentation mask. And the first layer of a trained CNN learns filters that look like the ones in this chapter, so knowing them tells you what the network is doing.

## Intuition

A grayscale image is a matrix of brightness values; a colour image is three such matrices stacked (height × width × channels). Almost everything in this chapter is one of three kinds of operation:

| kind | output pixel depends on | examples |
| --- | --- | --- |
| point operation | the same input pixel only | grayscale conversion, gamma, histogram equalisation |
| neighbourhood (filter) | a small window around the pixel | blur, sharpen, Sobel edges, Harris corners, morphology |
| geometric | a pixel elsewhere in the input | rotation, scaling, perspective warps |

Edge detection shows how they compose into a pipeline:

```mermaid
flowchart LR
  img([Grayscale image]):::client -->|"array H x W"| blur[Gaussian blur]:::service
  blur -->|"smoothed"| grad[Sobel gradient]:::service
  grad -->|"magnitude and angle"| nms[Non-maximum suppression]:::service
  nms -->|"thin ridges"| hyst[Hysteresis: high and low thresholds]:::service
  hyst -->|"binary edge map"| out[(Edges)]:::data
  img -.->|"noise skips the blur"| spur[Spurious edges everywhere]:::risk
  nms -.->|"one threshold only"| broken[Broken or noisy contours]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Each stage fixes a problem the previous one leaves: blurring removes noise that would look like edges, the gradient finds where brightness changes, suppression thins thick responses to one pixel, and two thresholds keep weak edge pixels only where they continue a strong edge.

## The idea, precisely

**Colour.** Luma (perceived brightness) is a weighted sum Y = 0.299 R + 0.587 G + 0.114 B with the BT.601 weights; green counts most because the eye is most sensitive to it. HSV re-expresses colour as hue H (which colour, an angle), saturation S = (max − min)/max (how pure) and value V = max(R, G, B) (how bright), which separates colour from brightness.

**Histogram equalisation.** For a uint8 image with N pixels let h(v) count pixels of level v and cdf(v) = Σ_{u ≤ v} h(u). The mapping

```text
v ↦ round( 255 · (cdf(v) − cdf_min) / (N − cdf_min) )
```

spreads the levels so the output histogram is as flat as possible, which stretches contrast where many pixels crowd together.

**Correlation and convolution.** With a kernel k of size (2r + 1) × (2r + 1),

```text
out[i, j] = Σ_{u=-r..r} Σ_{v=-r..r} k[u, v] · img[i + u, j + v]
```

is correlation; convolution flips the kernel first. Deep learning libraries compute correlation and call it convolution ([9.1](../../09-architectures/01-convolutional-networks/README.md)). The border needs a rule; we reflect the image at its edges.

**Gaussian blur and separability.** The 2-D Gaussian G(u, v) ∝ exp(−(u² + v²)/(2σ²)) factors as g(u) · g(v), so blurring with it equals a horizontal pass with the 1-D kernel g followed by a vertical pass: about 2(2r + 1) multiplications per pixel instead of (2r + 1)². Blurring averages away pixel noise and also fine detail; σ sets the scale.

**Sharpening.** The unsharp mask out = img + a · (img − blur(img)) adds back a multiple of the detail the blur removed.

**Gradients and Sobel.** The Sobel kernels combine a central difference [−1, 0, 1] along one axis with smoothing [1, 2, 1] across it. They estimate (∂I/∂x, ∂I/∂y), from which the magnitude |∇I| = √(Gx² + Gy²) and orientation θ = atan2(Gy, Gx) follow. An edge is a ridge of high magnitude running perpendicular to θ.

**Canny.** Blur with σ; compute the Sobel gradient; keep a pixel only if its magnitude is a local maximum along θ (quantised to 0°, 45°, 90°, 135°); finally mark pixels above a high threshold as edges and add pixels above a low threshold that are connected to an edge.

**Harris corners.** Shifting a small window by (Δy, Δx) changes its content by approximately [Δx Δy] M [Δx Δy]ᵀ, where the structure tensor

```text
M = Σ_window w · [[Ix², Ix·Iy], [Ix·Iy, Iy²]]
```

On a flat patch both eigenvalues of M are small; on an edge one is large; at a corner both are. Harris avoids computing eigenvalues with R = det(M) − k · trace(M)², k ≈ 0.04 to 0.06: R > 0 large at corners, R < 0 on edges.

**Geometric warps.** A rotation about a centre c is the homogeneous matrix A = T(c) · R(θ) · T(−c). *Forward mapping* sends each input pixel to A p and leaves holes where no pixel lands. *Inverse mapping* asks, for each output pixel q, where it came from, p = A⁻¹ q, and reads the input there. Since p is not an integer, the value is interpolated: bilinear interpolation averages the four surrounding pixels weighted by the area of the opposite sub-rectangle.

**Morphology.** On a binary mask, dilation sets a pixel if any pixel in its window is set; erosion keeps it only if all are. Opening (erode, then dilate) deletes specks smaller than the window; closing (dilate, then erode) fills small holes.

## Build it

The code is in [`src/image_processing.py`](src/image_processing.py). Our photo is one of the two sample images that ship with scikit-learn.

### Step 1: an image is an array

```python
import numpy as np
from sklearn.datasets import load_sample_image
from image_processing import *

rgb = load_sample_image("china.jpg")
print("shape", rgb.shape, "dtype", rgb.dtype, "range", rgb.min(), rgb.max())
gray = to_gray(rgb)
print("gray shape", gray.shape, "mean luma", round(gray.mean(), 2))
print("pixel (100, 200) RGB", rgb[100, 200].tolist(), "-> luma", round(gray[100, 200], 2))
hsv = rgb_to_hsv(rgb / 255.0)
print("same pixel HSV", np.round(hsv[100, 200], 3).tolist())
bgr = rgb[..., ::-1]
print("channels in BGR order by mistake: pixel luma", round(to_gray(bgr)[100, 200], 2),
      "| mean luma", round(to_gray(bgr).mean(), 2))
```

Expected output:

```text
shape (427, 640, 3) dtype uint8 range 0 255
gray shape (427, 640) mean luma 144.73
pixel (100, 200) RGB [123, 47, 11] -> luma 65.62
same pixel HSV [0.054, 0.911, 0.482]
channels in BGR order by mistake: pixel luma 44.9 | mean luma 144.02
```

The array is 427 rows by 640 columns by 3 channels of unsigned 8-bit integers. Swapping the channel order, a classic bug when one library loads images as BGR, turns this orange-brown pixel's luma from 66 into 46. The image average barely moves, because blues and reds partly cancel, so a quick check of the mean will not catch the bug, but every coloured object changes, and a model trained on one order and served the other sees a different world.

### Step 2: histograms and equalisation

A washed-out photo crowds its pixels into a narrow band of levels. We simulate one by squeezing the range into 90 to 150, then equalise.

```python
low = (90 + (gray / 255.0) * 60).astype(np.uint8)
eq = equalize(low)
for name, im in (("original", gray.astype(np.uint8)), ("low contrast", low), ("equalised", eq)):
    h = histogram(im)
    used = int((h > 0).sum())
    print(f"{name:13s} levels used {used:3d}, 5th-95th percentile {np.percentile(im, 5):5.1f} to {np.percentile(im, 95):5.1f}, std {im.std():5.1f}")
print("gamma 0.5 brightens a mid-grey of 0.25 to", gamma(np.array(0.25), 0.5).item(),
      "and gamma 2 darkens it to", gamma(np.array(0.25), 2.0).item())
```

Expected output:

```text
original      levels used 256, 5th-95th percentile  14.0 to 246.0, std  82.7
low contrast  levels used  61, 5th-95th percentile  93.0 to 148.0, std  19.5
equalised     levels used  60, 5th-95th percentile  13.0 to 252.0, std  75.6
gamma 0.5 brightens a mid-grey of 0.25 to 0.5 and gamma 2 darkens it to 0.0625
```

Equalisation stretches the 61 crowded levels back over the full range: the spread of values (standard deviation) grows more than threefold. It cannot invent levels, though; the output uses 60 distinct values (two neighbours merged), now spaced far apart, which shows as banding in smooth regions.

### Step 3: blur, denoise and sharpen

We add Gaussian noise with standard deviation 20 to the gray image and measure the peak signal-to-noise ratio (PSNR, higher is better) after blurring with growing σ. We also check that the separable blur equals the full 2-D convolution.

```python
rng = np.random.default_rng(0)
noisy = gray + rng.normal(0, 20, gray.shape)
print(f"noisy PSNR {psnr(gray, noisy):.2f} dB")
for s in (0.3, 0.5, 0.7, 1.0, 2.0):
    print(f"Gaussian sigma {s}: PSNR {psnr(gray, gaussian_blur(noisy, s)):.2f} dB")
print(f"box 3x3: PSNR {psnr(gray, box_blur(noisy, 3)):.2f} dB")
k1 = gaussian_kernel1d(1.5)
full2d = correlate2d(gray[:60, :60], np.outer(k1, k1))
sep = gaussian_blur(gray[:60, :60], 1.5)
print(f"separable vs 2-D kernel: max difference {np.abs(full2d - sep).max():.1e}, "
      f"multiplications per pixel {2 * len(k1)} vs {len(k1) ** 2}")
sharp = unsharp_mask(gray, 2.0, 1.0)
print(f"unsharp mask raises the mean gradient magnitude from {gradient_magnitude_orientation(gray)[0].mean():.1f} "
      f"to {gradient_magnitude_orientation(sharp)[0].mean():.1f}")
```

Expected output:

```text
noisy PSNR 22.10 dB
Gaussian sigma 0.3: PSNR 22.23 dB
Gaussian sigma 0.5: PSNR 24.76 dB
Gaussian sigma 0.7: PSNR 24.25 dB
Gaussian sigma 1.0: PSNR 22.79 dB
Gaussian sigma 2.0: PSNR 21.03 dB
box 3x3: PSNR 22.35 dB
separable vs 2-D kernel: max difference 3.1e-13, multiplications per pixel 26 vs 169
unsharp mask raises the mean gradient magnitude from 89.4 to 167.5
```

Blurring trades noise for detail: PSNR rises while σ removes more noise than signal, peaks, and falls once the blur erases real structure. Here the peak is at σ = 0.5: the photo is full of fine texture, so even σ = 1 already removes signal. The 3 × 3 box filter does worse than the Gaussian of similar width, because its sharp-edged window passes some high frequencies through and blurs others too much. The two blurs are the same numbers, but the separable one does 26 multiplications per pixel instead of 169.

### Step 4: edges, from Sobel to Canny

A white square on black is the cleanest test: its edges are known. We then add noise and compare a plain thresholded gradient with Canny.

```python
sq = square_image()
gx, gy = sobel(sq)
print("Sobel x on a row through the square's left edge:", gx[24, 9:15].tolist())
noisy_sq = sq + np.random.default_rng(1).normal(0, 0.2, sq.shape)
mag, theta = gradient_magnitude_orientation(noisy_sq)
true_edges = canny(sq, 1.0, 0.1, 0.3)
print("true edge pixels (Canny on the clean square):", int(true_edges.sum()))
naive = mag > 1.5
print("threshold the noisy gradient: edge pixels", int(naive.sum()))
for s in (1.0, 2.0):
    e = canny(noisy_sq, s, 0.2, 0.5)
    near = dilate(true_edges, 3)
    print(f"Canny sigma {s}: edge pixels {int(e.sum())}, of which near a true edge {int((e & near).sum())}")
photo_edges = canny(gray, 2.0, 20, 50)
print(f"Canny on the photo: {photo_edges.mean():.1%} of pixels are edges")
```

Expected output:

```text
Sobel x on a row through the square's left edge: [0.0, 0.0, 4.0, 4.0, 0.0, 0.0]
true edge pixels (Canny on the clean square): 120
threshold the noisy gradient: edge pixels 403
Canny sigma 1.0: edge pixels 592, of which near a true edge 94
Canny sigma 2.0: edge pixels 92, of which near a true edge 92
Canny on the photo: 7.3% of pixels are edges
```

The Sobel response is zero in flat regions and peaks at the boundary, spread over two pixels. Thresholding the noisy gradient marks hundreds of noise pixels as edges. Canny is only as good as its scale: with σ = 1 the noise survives the blur and, with these thresholds, Canny returns even more false edges than the naive threshold. With σ = 2 every one of its 92 pixels lies on the true outline, at the price of missing part of it (the true outline has 120 pixels), mostly near the corners where blurring rounds the square. Choosing σ and the two thresholds for your noise level is the whole craft of using Canny.

### Step 5: corners with Harris

```python
R = harris_response(sq)
print("strongest corners:", local_maxima(R, 0.1 * R.max())[:4])
print("response at a corner, an edge midpoint and the centre:",
      [round(float(R[p]), 3) for p in ((12, 12), (12, 24), (24, 24))])
rot = warp_affine(sq, rotation_about((23.5, 23.5), 30))
Rr = harris_response(rot)
print("after a 30 degree rotation:", local_maxima(Rr, 0.1 * Rr.max())[:4])
```

Expected output:

```text
strongest corners: [(12, 12), (12, 35), (35, 12), (35, 35)]
response at a corner, an edge midpoint and the centre: [20.251, -5.258, 0.0]
after a 30 degree rotation: [(19, 8), (39, 19), (8, 28), (28, 39)]
```

The four corners stand out with positive responses, the middle of an edge is negative, and flat regions are zero, exactly the eigenvalue picture. After rotation the detector still finds four corners, now at the rotated positions: the structure tensor's eigenvalues do not depend on orientation, which is why Harris corners were the workhorse of image matching before learned features.

### Step 6: rotate without holes

```python
A = rotation_about((23.5, 23.5), 30)
print("forward mapping leaves", forward_warp_holes(sq, A), "holes inside the rotated square")
smooth = warp_affine(sq, A)
print("inverse mapping: values in [", round(smooth.min(), 3), ",", round(smooth.max(), 3), "], area kept",
      round(smooth.sum() / sq.sum(), 4))
ramp = np.tile(np.linspace(0, 1, 48), (48, 1))           # brightness rises by 1/47 per column
yy, xx = np.mgrid[0:48, 0:47].astype(float)
xx += 0.3                                                 # sample 0.3 of a pixel to the right
bil = bilinear_sample(ramp, yy, xx)
nearest = ramp[yy.astype(int), np.round(xx).astype(int)]
exact = xx / 47
print(f"shift a ramp by 0.3 pixel: bilinear error {np.abs(bil - exact).max():.1e}, "
      f"nearest error {np.abs(nearest - exact).max():.4f} (0.3 of a step of {1 / 47:.4f})")
```

Expected output:

```text
forward mapping leaves 68 holes inside the rotated square
inverse mapping: values in [ 0.0 , 1.0 ], area kept 0.9997
shift a ramp by 0.3 pixel: bilinear error 2.2e-16, nearest error 0.0064 (0.3 of a step of 0.0213)
```

Pushing pixels forward leaves gaps wherever the rotated grid does not land on integer positions. Pulling each output pixel from the input never does, and bilinear interpolation keeps the total brightness (area) almost exactly. On a linear ramp, bilinear interpolation is exact, while nearest-neighbour snaps to the nearest pixel and is off by the whole shift. This matters in augmentation and resizing: nearest-neighbour is right for label masks (no invented classes between 0 and 1) and wrong for images.

### Step 7: clean a mask with morphology

A segmentation model's mask often has specks of false positives and small holes. We make one and clean it.

```python
rng = np.random.default_rng(2)
mask = np.zeros((40, 40), dtype=bool)
mask[10:30, 10:30] = True
holes = rng.random((40, 40)) < 0.05
specks = rng.random((40, 40)) < 0.03
dirty = (mask & ~holes) | specks
print("pixels wrong before:", int((dirty != mask).sum()))
print("after opening:", int((opening(dirty) != mask).sum()))
print("after closing then opening:", int((opening(closing(dirty)) != mask).sum()))
```

Expected output:

```text
pixels wrong before: 53
after opening: 37
after closing then opening: 9
```

Opening removes isolated specks but also enlarges the holes; closing first fills the holes, then opening removes the specks. Order matters, and the window size decides what counts as small.

### Step 8: a convolution can learn a classical filter

A convolutional layer is a learned filter. Given an image and its Sobel response, ordinary least squares over all 3 × 3 patches recovers the Sobel kernel exactly: the first layer of a CNN can learn edge detectors, and it does.

```python
X = patches(gray[:120, :120])
y = sobel(gray[:120, :120])[0][1:-1, 1:-1].ravel()
w, *_ = np.linalg.lstsq(X, y, rcond=None)
print(np.round(w.reshape(3, 3), 4) + 0.0)          # + 0.0 turns -0.0 into 0.0
```

Expected output:

```text
[[-1.  0.  1.]
 [-2.  0.  2.]
 [-1.  0.  1.]]
```

The recovered weights are the Sobel x kernel. A network trained on a real task learns kernels that are not exactly Sobel but play the same role: oriented edge and colour-contrast detectors in its first layer ([Zeiler and Fergus 2014](#references)).

## Use it

SciPy's `ndimage` implements every filter here, and matplotlib converts colour spaces. Our functions should agree to floating-point precision.

```python
import scipy.ndimage as ndi
from matplotlib.colors import rgb_to_hsv as mpl_hsv

print(f"gaussian_filter   {np.abs(gaussian_blur(gray, 2.0) - ndi.gaussian_filter(gray, 2.0)).max():.1e}")
print(f"sobel x           {np.abs(sobel(gray)[0] - ndi.sobel(gray, axis=1)).max():.1e}")
Ai = np.linalg.inv(A)
ref = ndi.affine_transform(sq, Ai[:2, :2], offset=Ai[:2, 2], order=1, mode="grid-constant")
print(f"affine_transform  {np.abs(warp_affine(sq, A) - ref).max():.1e}")
print(f"binary_opening    {int((opening(dirty) != ndi.binary_opening(dirty, np.ones((3, 3)))).sum())} pixels differ")
print(f"rgb_to_hsv        {np.abs(rgb_to_hsv(rgb / 255.0) - mpl_hsv(rgb / 255.0)).max():.1e}")
```

Expected output:

```text
gaussian_filter   1.4e-13
sobel x           2.3e-13
affine_transform  7.1e-15
binary_opening    0 pixels differ
rgb_to_hsv        2.2e-16
```

In production, OpenCV (`cv2.GaussianBlur`, `cv2.Canny`, `cv2.cornerHarris`, `cv2.warpAffine`) and scikit-image provide the same operations in optimised C, and torchvision's `transforms.v2` applies the geometric ones to images, boxes and masks together during training. None of them is installed here; the definitions above are what they compute, though conventions such as border handling and the order of colour channels (OpenCV uses BGR) differ.

## Common mistakes

- **Channel order and range.** OpenCV loads BGR, most other libraries RGB; some functions expect uint8 0 to 255, others float 0 to 1. Print the shape, dtype and range of every image entering a model, and keep preprocessing identical between training and serving.
- **Doing arithmetic in uint8.** `img + 50` on a uint8 array wraps around at 255 instead of saturating. Convert to float, compute, then clip and convert back.
- **Edges without smoothing.** Gradients amplify noise; always blur (or let Canny do it) before thresholding a gradient.
- **Forward mapping and nearest-neighbour for images.** Forward warps leave holes; nearest-neighbour resampling makes jagged images. Use inverse mapping with bilinear (or better) interpolation for images, and nearest-neighbour only for label masks.
- **Ignoring the border.** Zero padding darkens the frame of a blurred image and creates false edges along it. Choose reflection or replication unless you mean zero.

## Summary

- Images are H × W × C arrays; luma uses BT.601 weights 0.299, 0.587, 0.114, and HSV separates colour from brightness.
- Point operations (gamma, histogram equalisation) remap levels; equalisation stretched a 61-level image to the full range but cannot add levels.
- Filters are correlations with a kernel; the Gaussian is separable (26 instead of 169 multiplications for σ = 1.5) and denoising has an optimal σ, here 0.5.
- Canny = blur, Sobel gradient, non-maximum suppression, hysteresis; Harris finds corners from the structure tensor with R = det M − k trace² M.
- Warp by inverse mapping with bilinear interpolation; clean masks with opening and closing; and a CNN's first layer can learn these filters from data.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Szeliski, R. (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer. Chapters 3 (image processing) and 7 (feature detection). https://szeliski.org/Book/
- Gonzalez, R. C., Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
- Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 8(6), 679-698. https://doi.org/10.1109/TPAMI.1986.4767851
- Harris, C., Stephens, M. (1988). A combined corner and edge detector. *Proceedings of the Alvey Vision Conference*, 147-151.
- Duda, R. O., Hart, P. E. (1973). *Pattern Classification and Scene Analysis*. Wiley. (Publishes the Sobel-Feldman operator.)
- ITU-R (2011). Recommendation BT.601-7: Studio encoding parameters of digital television for standard 4:3 and wide-screen 16:9 aspect ratios.
- Zeiler, M. D., Fergus, R. (2014). Visualizing and understanding convolutional networks. *ECCV 2014*. https://arxiv.org/abs/1311.2901
