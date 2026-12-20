# 10.12 Keypoints and pose estimation

> Track: **Deep** · Time: ~80 min · Prerequisites: [10.2 Detection and segmentation](../02-detection-and-segmentation/README.md), [10.11 Camera geometry and 3-D vision](../11-camera-geometry-and-3d-vision/README.md), [9.1 Convolutional networks](../../09-architectures/01-convolutional-networks/README.md)
>
> You will be able to: encode keypoints as Gaussian heatmaps and decode them with sub-pixel accuracy, explain why heatmap networks beat direct coordinate regression, score predictions with PCK and OKS, use flip test-time augmentation correctly, group detected joints into people bottom-up, align poses with Procrustes, and explain the depth ambiguity of lifting 2-D poses to 3-D.

**Origin.** Predicting a heatmap per joint with a fully convolutional network replaced direct coordinate regression ([Toshev and Szegedy 2014](#references)) after [Tompson et al. 2014](#references); stacked hourglass networks ([Newell et al. 2016](#references)) and HRNet ([Sun et al. 2019](#references)) refined the architecture, and [Zhang et al. 2020](#references) (DARK) showed how much the decoding step matters. Bottom-up multi-person pose with part affinity fields is OpenPose ([Cao et al. 2017](#references)); the COCO keypoint benchmark defines OKS. Lifting 2-D joints to 3-D with a simple network is [Martinez et al. 2017](#references). Bounding-box detection, which top-down pose methods run first, is in [10.2](../02-detection-and-segmentation/README.md).

## Why this matters

A keypoint is a named point on an object: a person's elbow, a face's eye corner, a hand's fingertip, a car's wheel centre, a product's corners on a shelf. Pose estimation turns pixels into a skeleton that downstream code can reason about: fitness apps count repetitions, sign-language systems read hands, robots grasp objects by their keypoints, AR filters track faces, sports analytics measure a pitcher's arm angle. The modelling choices here (heatmaps, decoding, metrics, grouping) are also the template for any dense localisation problem, including facial landmarks, medical landmark detection and the keypoint heads of detectors.

## Intuition

Asking a network to output "the elbow is at (17.3, 9.8)" forces it to squeeze spatial information through dense layers that have no notion of position. Asking it instead for an image that is bright where the elbow is and dark elsewhere keeps the output in the same coordinate frame as the input, so convolution's translation equivariance does the work.

```mermaid
flowchart TD
  img([Image]):::client --> q{"One person per crop,<br/>or many people?"}
  q -->|"top-down"| det[Detect people boxes,<br/>crop each]:::service
  det --> fcn[Heatmap network:<br/>one map per joint]:::service
  q -->|"bottom-up"| fcn2[Heatmap network on the whole image,<br/>plus limb evidence]:::service
  fcn2 --> peaks[Find all peaks per joint type]:::service
  peaks --> grp[Group peaks into people by<br/>limb scores and matching]:::service
  grp -->|"crossing limbs"| wrong[Joints assigned to<br/>the wrong person]:::risk
  fcn --> dec[Decode each map:<br/>argmax plus sub-pixel refinement]:::service
  grp --> dec
  dec -->|"quantised argmax"| bias[Error up to half a<br/>heatmap pixel times the stride]:::risk
  dec --> out[(Skeleton: joint coordinates<br/>and confidences)]:::data
  out -->|"optional"| lift[Lift to 3-D]:::service
  lift -->|"one view"| amb[Depth sign of each bone<br/>is ambiguous]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Top-down pipelines crop first and run one network per person; bottom-up pipelines find every joint first and solve an assignment problem. Both end with the same decoding step, and the red boxes are the three places accuracy is usually lost.

## The idea, precisely

**Heatmap targets.** For joint k at (x_k, y_k), the target is H_k(u, v) = exp(−((u − x_k)² + (v − y_k)²) / 2σ²) on a grid that is usually the input divided by a stride of 4. The network is trained with mean squared error per pixel. σ trades localisation sharpness against how easy the target is to learn.

**Decoding.** The argmax of a heatmap is quantised to the grid: up to half a heatmap pixel off in each axis, times the stride in input pixels. Three refinements:

- *Quarter offset*: shift the argmax 0.25 towards the larger neighbour (used by many codebases).
- *Soft-argmax*: the expected position under softmax(β H). Differentiable, so it can be trained end to end, but biased towards the window centre unless β is large.
- *Taylor (DARK)*: fit a quadratic to log H around the maximum. For a Gaussian, log H is exactly quadratic, so one Newton step x − H′/H″ recovers the true centre.

**Metrics.** *PCK@τ*: the fraction of joints within τ of the truth (τ is often a fraction of the head or torso size). *OKS* (COCO): for each joint, exp(−d² / (2 s² κ²)), with s² the object area and κ a per-joint constant (eyes small, hips large), averaged over visible joints; OKS plays the role IoU plays for boxes, and AP is computed at OKS thresholds 0.5 to 0.95.

**Flip test-time augmentation.** Run the network on the image and its mirror, flip the second heatmaps back, *swap left and right joints*, and average. Forgetting the swap averages a left wrist with a right wrist.

**Bottom-up grouping.** Detect all peaks of each joint type. For each limb (shoulder–elbow, elbow–wrist), score every candidate pair by evidence along the segment between them (OpenPose learns a part affinity field, a 2-D vector per pixel pointing along the limb, and integrates it along the segment), then solve a bipartite matching (Hungarian algorithm) per limb and chain the matches into people.

**Procrustes and 3-D.** Comparing poses usually removes a global similarity transform first: find rotation R, scale s and translation t minimising Σ |s R p_i + t − q_i|², solved by SVD of the cross-covariance (Kabsch, Umeyama). MPJPE is the mean joint distance; PA-MPJPE is MPJPE after Procrustes alignment. A single orthographic view gives each bone's 2-D projection; with known bone length L, |Δz| = √(L² − |Δxy|²) but its *sign* is unknown, so an arm of two bones has four 3-D poses that all project to the same 2-D skeleton. Learned lifters resolve the ambiguity with priors on plausible poses, temporal context, or multiple cameras.

## Build it

The code is in [`src/pose_keypoints.py`](src/pose_keypoints.py). The data are synthetic arms: three joints (shoulder, elbow, wrist) with blobs of decreasing size so the network can tell them apart, drawn on a 32 × 32 image with noise.

### Step 1: encode and decode a heatmap

Place 300 points at random sub-pixel positions, render their heatmaps, and decode them four ways.

```python
import numpy as np
import torch
from pose_keypoints import *

rng = np.random.default_rng(0)
decoders = {"argmax": decode_argmax, "quarter offset": decode_quarter_offset,
            "soft-argmax": decode_soft_argmax, "Taylor (DARK)": decode_taylor}
for stride in (1, 4):
    errs = {k: [] for k in decoders}
    for _ in range(300):
        x, y = rng.uniform(5, 27, 2)
        hm = gaussian_heatmap(32 // stride, 32 // stride, x / stride, y / stride, sigma=2.0 / stride)
        for k, f in decoders.items():
            errs[k].append(np.hypot(*(np.array(f(hm)) * stride - [x, y])))
    print(f"stride {stride}: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in errs.items()))
```

Expected output:

```text
stride 1: argmax 0.383, quarter offset 0.194, soft-argmax 0.278, Taylor (DARK) 0.000
stride 4: argmax 1.546, quarter offset 0.806, soft-argmax 3.129, Taylor (DARK) 0.118
```

Plain argmax is off by about a third of a heatmap pixel on average, which at stride 4 is more than a full input pixel. The quarter-offset trick halves that; the Taylor step is exact on a clean Gaussian (at stride 4 the bump is too narrow to sample well, so it is merely the best). Soft-argmax with β = 1 is pulled towards the centre of its window; on the coarse stride-4 map that makes it worse than argmax. It needs a sharply peaked heatmap or a large β, which is why end-to-end soft-argmax methods learn the sharpness.

### Step 2: regress coordinates or predict heatmaps

Train both kinds of network on 2,000 arms and test on 500.

```python
Xtr, Jtr = make_arm_dataset(2000, seed=1)
Xte, Jte = make_arm_dataset(500, seed=2)
print("images", tuple(Xtr.shape), "joints", Jtr.shape)
torch.manual_seed(0)

reg = fit(RegressNet(), Xtr, torch.tensor(Jtr, dtype=torch.float32), epochs=10)
hmn = fit(HeatmapNet(width=24), Xtr, heatmap_targets(Jtr, 32), epochs=10)
p_reg = predict_regress_joints(reg, Xte)
p_hm = predict_heatmap_joints(hmn, Xte)
for name, p in [("direct regression", p_reg), ("heatmaps + Taylor", p_hm)]:
    print(f"{name:18}: mean error {mean_error(p, Jte):.2f} px, PCK@1px {pck(p, Jte, 1):.3f}, PCK@3px {pck(p, Jte, 3):.3f}")
per_joint = np.linalg.norm(p_hm - Jte, axis=-1).mean(0)
print("heatmap error per joint (shoulder, elbow, wrist):", per_joint.round(2))
print("same heatmap net, argmax decoding:", round(mean_error(predict_heatmap_joints(hmn, Xte, decode_argmax), Jte), 2))
```

Expected output:

```text
images (2000, 1, 32, 32) joints (2000, 3, 2)
direct regression : mean error 2.55 px, PCK@1px 0.119, PCK@3px 0.673
heatmaps + Taylor : mean error 0.30 px, PCK@1px 0.983, PCK@3px 1.000
heatmap error per joint (shoulder, elbow, wrist): [0.16 0.28 0.47]
same heatmap net, argmax decoding: 0.52
```

The heatmap network is eight times more accurate with a fraction of the parameters (about 16 thousand against 280 thousand), and the choice of decoder alone changes its error noticeably. Direct regression has to learn the mapping from features to absolute coordinates through a dense layer; a fully convolutional heatmap network only has to recognise "elbow here", everywhere.

### Step 3: metrics, and flip test-time augmentation

```python
kappa = np.array([0.08, 0.07, 0.06])
area = 20.0 ** 2
oks_hm = np.mean([oks(p, t, area, kappa) for p, t in zip(p_hm, Jte)])
oks_reg = np.mean([oks(p, t, area, kappa) for p, t in zip(p_reg, Jte)])
print(f"mean OKS: heatmaps {oks_hm:.3f}, regression {oks_reg:.3f}")
print(f"fraction with OKS >= 0.75: heatmaps {np.mean([oks(p, t, area, kappa) >= 0.75 for p, t in zip(p_hm, Jte)]):.3f},",
      f"regression {np.mean([oks(p, t, area, kappa) >= 0.75 for p, t in zip(p_reg, Jte)]):.3f}")

flip_hm = flip_predict(hmn, Xte).numpy()
p_flip = np.array([[decode_taylor(h) for h in m] for m in flip_hm])
print(f"flip TTA: mean error {mean_error(p_flip, Jte):.3f} px (without: {mean_error(p_hm, Jte):.3f})")
wrong = flip_predict(hmn, Xte, flip_pairs=[(0, 2)]).numpy()
p_wrong = np.array([[decode_taylor(h) for h in m] for m in wrong])
print(f"flip TTA that swaps two joints which are not mirror pairs: {mean_error(p_wrong, Jte):.2f} px")
```

Expected output:

```text
mean OKS: heatmaps 0.958, regression 0.332
fraction with OKS >= 0.75: heatmaps 0.998, regression 0.022
flip TTA: mean error 0.286 px (without: 0.303)
flip TTA that swaps two joints which are not mirror pairs: 4.03 px
```

OKS turns pixel distances into a 0-to-1 score that is forgiving for large objects and loose joints, and the thresholded fraction is how COCO AP is built. Flip averaging helps a little for free. Our arms have no left and right, so no swap is needed; swapping the wrong channels (here shoulder and wrist, the analogue of forgetting or misconfiguring the left-right swap on a person) destroys the predictions.

### Step 4: bottom-up grouping of two arms

Two arms per 40 × 40 image, limbs allowed to cross. To isolate the grouping step, we give both methods the true joint positions as candidates.

```python
rng = np.random.default_rng(5)
scores = {"limb evidence + Hungarian": [], "nearest joint": []}
for _ in range(200):
    img, true = two_arm_image(rng)
    cands = [true[:, k] for k in range(N_JOINTS)]
    scores["limb evidence + Hungarian"].append(match_people(group_instances(img, cands), true))
    scores["nearest joint"].append(match_people(nearest_grouping(cands), true))
for k, v in scores.items():
    print(f"{k:26}: {np.mean(v):.3f} of arms assembled correctly")
```

Expected output:

```text
limb evidence + Hungarian : 0.960 of arms assembled correctly
nearest joint             : 0.723 of arms assembled correctly
```

Chaining each joint to the nearest candidate fails whenever two arms are close; scoring each pair by what lies between them and solving the assignment jointly assembles almost every arm. The remaining failures are crossings where both pairings run along drawn limbs, which is why OpenPose learns a *directional* field rather than a scalar one.

### Step 5: Procrustes alignment and the depth ambiguity

1,000 random 3-D arms with bone lengths 1.0 and 0.8, seen orthographically along z.

```python
A = random_3d_arms(1000)
lifted = lift_baseline(A[..., :2])
print(f"bone lengths of the lifted arms: {np.linalg.norm(np.diff(lifted, axis=1), axis=-1).mean(0).round(3)}")
print(f"MPJPE of always choosing +dz:  {mpjpe(lifted, A):.3f}")
oracle = lifted.copy()
for k in (1, 2):
    sign = np.sign(A[:, k, 2] - A[:, k - 1, 2])
    oracle[:, k, 2] = oracle[:, k - 1, 2] + sign * np.abs(lifted[:, k, 2] - lifted[:, k - 1, 2])
print(f"MPJPE with the true signs:     {mpjpe(oracle, A):.3f}")
print(f"PA-MPJPE of the + choice:      {np.mean([mpjpe(procrustes_align(l, a), a) for l, a in zip(lifted, A)]):.3f}")
R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
print("Procrustes undoes a rotation, scale and shift exactly:",
      np.allclose(procrustes_align(2 * A[0] @ R.T + 5, A[0]), A[0]))
```

Expected output:

```text
bone lengths of the lifted arms: [1.  0.8]
MPJPE of always choosing +dz:  0.470
MPJPE with the true signs:     0.000
PA-MPJPE of the + choice:      0.065
Procrustes undoes a rotation, scale and shift exactly: True
```

From 2-D joints and bone lengths alone, the depth of each bone is known up to its sign, and guessing wrong costs half a bone length on average; with the right signs the reconstruction is exact. PA-MPJPE looks much better than MPJPE because a rotation can absorb much of a wrong depth sign on a three-joint arm: report both, since alignment can hide real errors.

## Use it

Production pose estimators (MMPose, the HRNet and ViTPose families, MediaPipe for phones) use exactly this recipe: a backbone, heatmaps at stride 4, DARK-style decoding, flip test-time augmentation with configured flip pairs, and OKS-based AP on COCO. The check below verifies our OKS against the formula as COCO defines it, using the published κ for the 17 COCO keypoints (σ_i, with κ = 2σ).

```python
sigmas = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10
kappas = 2 * sigmas
truth = np.random.default_rng(0).uniform(0, 100, (17, 2))
pred = truth + 3.0
area = 80.0 * 60.0
coco = np.mean(np.exp(-(18.0) / (2 * area * kappas ** 2)))
print(f"our OKS {oks(pred, truth, area, kappas):.4f}, COCO formula {coco:.4f}")
print("perfect prediction gives OKS 1:", oks(truth, truth, area, kappas) == 1.0)
```

Expected output:

```text
our OKS 0.8204, COCO formula 0.8204
perfect prediction gives OKS 1: True
```

A 3-pixel error on every joint of a person of 80 × 60 pixels scores well on the hips (κ large) and poorly on the eyes (κ small): OKS is calibrated to how precisely humans themselves annotate each joint.

## Common mistakes

- **Decoding with plain argmax at stride 4.** That alone costs more than a pixel; use sub-pixel refinement.
- **Flip augmentation without swapping left and right joints**, or with a wrong flip-pair list: the averaged heatmap has two peaks.
- **Comparing PCK numbers across papers with different normalisations** (head size, torso size, bounding box). Check what τ is relative to.
- **Augmenting images without transforming the keypoints identically**, including the flip swap and clipping joints that leave the crop (mark them invisible).
- **Reporting only PA-MPJPE.** Procrustes alignment removes global errors, including some depth-sign mistakes.
- **Training heatmaps with too small a σ** at a coarse stride: the target is a single pixel and the network learns slowly.

## Summary

- Heatmap regression keeps the output in image coordinates and beats direct coordinate regression; in step 2 the error was several times lower.
- Decoding matters: argmax is quantised, quarter offset halves the error, and a Taylor step on log H is exact for a Gaussian.
- PCK counts joints within a threshold; OKS scores each joint relative to object size and per-joint tolerance, and drives COCO AP.
- Flip TTA averages mirrored predictions and needs a correct left-right swap.
- Bottom-up methods group joints by limb evidence and per-limb matching; nearest-neighbour chaining fails on close people.
- Lifting one view to 3-D leaves the depth sign of each bone ambiguous; Procrustes-aligned metrics can hide such errors.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Toshev, A., Szegedy, C. (2014). DeepPose: human pose estimation via deep neural networks. *CVPR 2014*. https://arxiv.org/abs/1312.4659
- Tompson, J., Jain, A., LeCun, Y., Bregler, C. (2014). Joint training of a convolutional network and a graphical model for human pose estimation. *NeurIPS 2014*. https://arxiv.org/abs/1406.2984
- Newell, A., Yang, K., Deng, J. (2016). Stacked hourglass networks for human pose estimation. *ECCV 2016*. https://arxiv.org/abs/1603.06937
- Cao, Z., Simon, T., Wei, S.-E., Sheikh, Y. (2017). Realtime multi-person 2D pose estimation using part affinity fields. *CVPR 2017*. https://arxiv.org/abs/1611.08050
- Martinez, J., Hossain, R., Romero, J., Little, J. J. (2017). A simple yet effective baseline for 3D human pose estimation. *ICCV 2017*. https://arxiv.org/abs/1705.03098
- Sun, K., Xiao, B., Liu, D., Wang, J. (2019). Deep high-resolution representation learning for human pose estimation. *CVPR 2019*. https://arxiv.org/abs/1902.09212
- Zhang, F., Zhu, X., Dai, H., Ye, M., Zhu, C. (2020). Distribution-aware coordinate representation for human pose estimation. *CVPR 2020*. https://arxiv.org/abs/1910.06278
- Xu, Y., Zhang, J., Zhang, Q., Tao, D. (2022). ViTPose: simple vision transformer baselines for human pose estimation. *NeurIPS 2022*. https://arxiv.org/abs/2204.12484
- Lin, T.-Y. et al. (2014). Microsoft COCO: common objects in context (keypoint evaluation). https://cocodataset.org/#keypoints-eval
