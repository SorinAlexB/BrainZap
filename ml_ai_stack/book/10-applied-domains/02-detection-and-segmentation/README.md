# 10.2 Object detection and segmentation

> Track: **Deep** · Time: ~90 min · Prerequisites: [10.1 Image classification and transfer learning](../01-image-classification-and-transfer/README.md), [9.1 Convolutional neural networks](../../09-architectures/01-convolutional-networks/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: compute IoU, non-maximum suppression, anchor boxes and mean average precision from scratch, explain how one-stage and two-stage detectors differ, and train a tiny U-Net to segment shapes.

**Origin.** Modern CNN detectors start with R-CNN ([Girshick et al. 2014](#references)). Faster R-CNN ([Ren et al. 2015](#references)) introduced the region proposal network and *anchor boxes*; YOLO ([Redmon et al. 2016](#references)) framed detection as a single regression from the image to a grid of boxes. For segmentation, the fully convolutional network ([Long et al. 2015](#references)) and U-Net ([Ronneberger et al. 2015](#references)) established the encoder-decoder design used to this day. The mAP metric comes from the PASCAL VOC challenge ([Everingham et al. 2010](#references)) and was extended by COCO ([Lin et al. 2014](#references)).

## Why this matters

Classification says *what* is in an image. Most real vision products need *where*: a self-checkout must count every item, a medical tool must outline the tumour, a robot must know where the cup's handle is. The two standard answers are boxes (detection) and per-pixel labels (segmentation). Both come with their own bookkeeping, IoU, NMS and mAP, and bugs in that bookkeeping are common: a wrong box format or a forgotten NMS step can make a good model score badly, or a bad one look good.

## Intuition

Three tasks, from coarse to fine:

| Task | Output for one image | Typical metric |
| --- | --- | --- |
| Classification | one label | accuracy |
| Detection | a list of (box, class, score) | mAP |
| Semantic segmentation | a class for every pixel | IoU of the object class (mean IoU averages it over classes) |

(Instance segmentation combines the last two: one mask per object. Mask R-CNN, [He et al. 2017](#references), adds a mask head to Faster R-CNN.)

A detector does not output "the" box. It scores thousands of candidate boxes and keeps the good ones. So every detector has the same three pieces of plumbing:

1. **IoU** (intersection over union) measures how well two boxes overlap: 1 for identical boxes, 0 for disjoint ones.
2. **NMS** (non-maximum suppression) removes duplicates: keep the highest-scoring box, delete every other box that overlaps it by more than a threshold, repeat.
3. **mAP** (mean average precision) grades the final list: sort detections by score, call each one right or wrong by IoU with the ground truth, and measure the area under the precision-recall curve.

```mermaid
flowchart LR
    I[Image] --> B[CNN backbone]
    B --> H[Head: scores and box offsets for every anchor]
    H --> D[Decode offsets into boxes]
    D --> N[NMS per class]
    N --> O[Final detections]
    O --> M[mAP against ground truth]
```

## The idea, precisely

**Boxes.** We write a box as corners (x1, y1, x2, y2) with x1 < x2, y1 < y2; image y grows downwards. Some libraries use (x, y, w, h) or centre format. Converting the format wrongly is the most common detection bug.

**IoU.** For boxes A and B,

```text
IoU(A, B) = area(A ∩ B) / area(A ∪ B),   area(A ∪ B) = area(A) + area(B) − area(A ∩ B)
A ∩ B = (max(x1A, x1B), max(y1A, y1B), min(x2A, x2B), min(y2A, y2B)), empty if a side is negative
```

**Anchors.** A detector head sits on a feature map of size H'×W' with stride s (each cell covers s×s input pixels). At every cell centre ((j + 0.5)s, (i + 0.5)s) it places A fixed reference boxes, the *anchors*, of several sizes and aspect ratios. For each anchor it predicts a class score and four offsets (tx, ty, tw, th). Faster R-CNN parameterises a box with centre (x, y) and size (w, h), relative to an anchor (xa, ya, wa, ha), as

```text
tx = (x − xa) / wa     ty = (y − ya) / ha     tw = log(w / wa)     th = log(h / ha)
```

Dividing by the anchor size makes the targets scale-free; the log keeps w and h positive after decoding with exp. Ren et al. used 3 sizes (box areas 128², 256², 512² pixels) × 3 aspect ratios (1:1, 1:2, 2:1) = 9 anchors per cell. Training labels each anchor positive if its IoU with some ground-truth box is above 0.7 (or it is that box's best anchor), negative if its IoU with every ground-truth box is below 0.3, and ignores the rest (our code uses ≥ 0.7, which only matters for exact ties).

**Two-stage vs one-stage.** Faster R-CNN is *two-stage*: a region proposal network scores anchors as object or not, the best few hundred proposals are cropped from the feature map (RoI pooling), and a second head classifies each and refines its box. YOLO is *one-stage*: the original version divides the image into an S×S grid, and each cell directly predicts B boxes with confidences and C class probabilities, an S×S×(5B + C) tensor (7×7×30 for S = 7, B = 2, C = 20 on PASCAL VOC). One-stage detectors are simpler and faster; two-stage ones were historically more accurate. Later designs (SSD, RetinaNet with the focal loss, anchor-free detectors such as FCOS, and set-prediction Transformers such as DETR) blur the line, but all of them still need IoU and most still need NMS.

**Average precision.** For one class, pool the detections of all images and sort them by score. Walk down the list: a detection is a *true positive* if it overlaps a not-yet-matched ground-truth box of that class with IoU ≥ t (usually t = 0.5), otherwise a *false positive* (this includes a second detection of an object already found). After k detections,

```text
precision(k) = TP(k) / k          recall(k) = TP(k) / (number of ground-truth boxes)
```

AP is the area under the precision-recall curve. PASCAL VOC (since 2010) first replaces each precision by the maximum precision at any equal or higher recall, which makes the curve monotone, then sums precision × recall-step. COCO averages that monotone precision at the 101 recall values 0, 0.01, ..., 1. **mAP** averages AP over classes. COCO's headline number, often written AP or mAP@[.5:.95], also averages over the ten IoU thresholds 0.50, 0.55, ..., 0.95, so it rewards tight boxes.

**Semantic segmentation.** The network outputs a K-channel score map of the same height and width as the image; training is cross-entropy applied at every pixel. Quality is measured per class with the IoU of the predicted and true masks (also called the Jaccard index), or with the Dice coefficient 2|A ∩ B| / (|A| + |B|). Dice and IoU are monotone in each other: Dice = 2·IoU / (1 + IoU).

**U-Net.** Pooling makes features more semantic but blurs *where* things are. U-Net's encoder downsamples to capture context; its decoder upsamples with transposed convolutions; and **skip connections** concatenate each encoder feature map with the decoder map of the same resolution, so fine spatial detail lost by pooling comes back for the final per-pixel decision.

```mermaid
flowchart LR
    x[Image 32x32] --> e1[enc1 32x32]
    e1 --> p1[pool] --> e2[enc2 16x16]
    e2 --> p2[pool] --> b[bottleneck 8x8]
    b --> u2[up 16x16] --> c2[concat with enc2] --> d2[dec2 16x16]
    d2 --> u1[up 32x32] --> c1[concat with enc1] --> d1[dec1 32x32]
    d1 --> y[per-pixel scores]
    e2 -. skip .-> c2
    e1 -. skip .-> c1
```

**Fully convolutional networks.** A classifier that ends in Flatten and a dense layer needs one input size. But a dense layer from a c×h×w feature map to K outputs is the same linear map as a convolution with K kernels of size h×w over c channels; only the weights' shape differs (reshape the K×(c·h·w) matrix to K×c×h×w). With that change the network accepts any larger image and returns a *score map*: one K-vector per window position, the same answer as running the classifier on every crop. The shared computation makes it far cheaper than cropping, because neighbouring crops overlap. Dense per-pixel prediction (Long et al. 2015) then comes from upsampling the map. Mind the stride: with pooling inside the network, windows shift by the total stride, not by one pixel.

**Set prediction (DETR).** Instead of anchors and NMS, a Transformer decoder takes N learned *object queries* and outputs N (class, box) pairs in parallel, with N larger than any image's object count. The class set has one extra "no object" label. To train it, the N predictions and the T ground-truth objects are put in one-to-one correspondence by the **Hungarian algorithm** on a matching cost for pair (i, j),

```text
cost(i, j) = - p_i(class_j)  +  λ_L1 · |box_i - box_j|_1  -  λ_giou · GIoU(box_i, box_j)
```

(the Hungarian algorithm finds the permutation of minimum total cost; `scipy.optimize.linear_sum_assignment`). Matched queries are trained toward their target (cross-entropy plus L1 and GIoU box losses), and every unmatched query toward "no object", with that class down-weighted because it dominates. **There is no NMS** because the loss is set-level and one-to-one: if two queries predict the same object, only one can be matched, the other is told "no object", so duplicates are punished during training and the model learns to emit one box per object. GIoU, from Exercise 3, replaces plain IoU in the loss because it still has a gradient when boxes do not overlap.

**Tracking (SORT).** Detection per frame does not say that the person in frame 10 is the person in frame 9. SORT (Bewley et al. 2016) is the simplest answer: give each tracked object a Kalman filter with a constant-velocity model; each frame, *predict* where every track should be, match predictions to the new detections by IoU with the Hungarian algorithm, *update* the matched filters with their detections, start a new track from every unmatched detection, and delete a track that has gone unmatched for too long. The Kalman filter keeps a Gaussian belief (mean x, covariance P) over the box state (centre, size, velocity):

```text
predict:  x = F x             P = F P Fᵀ + Q
update:   S = H P Hᵀ + R      K = P Hᵀ S⁻¹      x = x + K (z - H x)      P = (I - K H) P
```

with F adding the velocity to the centre. DeepSORT adds an appearance embedding, a small CNN's feature vector of each box's crop, and mixes the cosine distance between a track's recent embeddings and a detection into the matching cost; this lets a track survive long occlusions, where the motion model alone has drifted, and cuts identity switches when objects cross.

## Build it

Steps 1 to 5 live in [`src/boxes_and_masks.py`](src/boxes_and_masks.py); Steps 6 to 8 in [`src/fully_conv.py`](src/fully_conv.py), [`src/set_prediction.py`](src/set_prediction.py) and [`src/sort_tracking.py`](src/sort_tracking.py).

### Step 1: IoU by hand and in code

A = (0, 0, 4, 4) and B = (2, 2, 6, 6) are 4×4 squares overlapping in the 2×2 square (2, 2, 4, 4). Intersection 4, union 16 + 16 − 4 = 28, IoU = 4/28 = 1/7 ≈ 0.143. A box shifted by a quarter of its width already loses a lot of IoU, which is why IoU ≥ 0.5 is a meaningful bar.

```python
import numpy as np
import torch

torch.set_num_threads(1)   # same thread count everywhere, so the printed numbers reproduce

from boxes_and_masks import (TinyUNet, average_precision, box_iou, decode_boxes, dice,
                             encode_boxes, fake_detector, label_anchors, make_anchors,
                             make_shapes, mask_iou, match_detections, mean_average_precision,
                             nms, precision_recall, random_scene, train_segmenter)

A = np.array([[0, 0, 4, 4]])
B = np.array([[2, 2, 6, 6], [1, 0, 5, 4], [10, 10, 12, 12]])
print(np.round(box_iou(A, B), 3))
```

Expected output:

```text
[[0.143 0.6   0.   ]]
```

The second box is A shifted right by 1 (a quarter of its width): intersection 12, union 20, IoU 0.6. The third does not touch A.

### Step 2: non-maximum suppression

Three detections fire on one object and two on another.

```python
boxes = np.array([[10, 10, 50, 50], [12, 11, 52, 49], [8, 12, 48, 52],
                  [60, 60, 90, 90], [62, 58, 91, 88]], dtype=float)
scores = np.array([0.9, 0.8, 0.7, 0.85, 0.6])
keep = nms(boxes, scores, iou_threshold=0.5)
print("kept indices:", keep.tolist())
print("IoU of box 0 with boxes 1, 2:", np.round(box_iou(boxes[0], boxes[1:3]), 3))
```

Expected output:

```text
kept indices: [0, 3]
IoU of box 0 with boxes 1, 2: [[0.862 0.822]]
```

Greedy NMS kept the best box of each cluster. Its weakness is visible too: two different people standing close together overlap heavily, and NMS deletes one of them whenever their IoU exceeds the threshold. The threshold trades duplicates against such misses.

### Step 3: anchors and box encoding

A 2×2 feature map with stride 16 (a 32×32 image), one size (16) and three aspect ratios gives 2 · 2 · 3 = 12 anchors.

```python
anchors = make_anchors(2, 2, stride=16, sizes=(16.0,), ratios=(0.5, 1.0, 2.0))
print(anchors.shape)
print(np.round(anchors[:3], 2))     # the three anchors of the top-left cell, centre (8, 8)

gt = np.array([[0.0, 2.0, 22.0, 14.0]])
deltas = encode_boxes(np.repeat(gt, 3, axis=0), anchors[:3])
print("targets (tx, ty, tw, th):")
print(np.round(deltas, 3))
print("decode(encode(gt)) == gt:", np.allclose(decode_boxes(deltas, anchors[:3]), gt))

labels, matched = label_anchors(anchors, gt, pos_iou=0.7, neg_iou=0.3)
print("anchor labels:", labels.tolist())
print("best IoU per anchor:", np.round(box_iou(anchors, gt).ravel(), 2).tolist())
```

Expected output:

```text
(12, 4)
[[-3.31  2.34 19.31 13.66]
 [ 0.    0.   16.   16.  ]
 [ 2.34 -3.31 13.66 19.31]]
targets (tx, ty, tw, th):
[[ 0.133  0.    -0.028  0.059]
 [ 0.188  0.     0.318 -0.288]
 [ 0.265  0.     0.665 -0.634]]
decode(encode(gt)) == gt: True
anchor labels: [1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
best IoU per anchor: [0.72, 0.59, 0.35, 0.25, 0.16, 0.09, 0.0, 0.0, 0.03, 0.0, 0.0, 0.01]
```

Ratio 0.5 means height/width = 0.5: a wide anchor, 22.6 × 11.3, with the same area 16² = 256 as the square one. The ground-truth box is 22 wide and 12 tall with centre (11, 8). Check one target by hand for the square anchor (centre (8, 8), size 16): tx = (11 − 8)/16 = 0.1875, tw = log(22/16) = 0.318. The wide anchor has nearly the right shape, so its tw and th are close to 0 and its IoU (0.72) passes the 0.7 bar: it is the positive. The square and tall anchors of the same cell land in the ignore band (0.3 to 0.7), and anchors of the other cells are negatives. If no anchor had reached 0.7, the rule "every ground-truth box gets its best anchor" would still have made anchor 0 positive.

### Step 4: mAP on a synthetic detector

We make 50 scenes with 1 to 5 objects of 2 classes, then imitate a raw detector: each object gets three jittered boxes with decreasing scores, 10% of objects are missed, and every image has two false alarms.

```python
rng = np.random.default_rng(0)
gts = [random_scene(rng, n_objects=int(rng.integers(1, 6))) for _ in range(50)]
raw = [fake_detector(g, rng) for g in gts]


def apply_nms(det, thr=0.5):
    """Class-wise NMS: boxes of different classes never suppress each other."""
    keep = []
    for c in np.unique(det["labels"]):
        idx = np.flatnonzero(det["labels"] == c)
        keep.extend(idx[nms(det["boxes"][idx], det["scores"][idx], thr)])
    keep = np.array(sorted(keep), dtype=int)
    return {k: v[keep] for k, v in det.items()}


clean = [apply_nms(d) for d in raw]
n_gt = sum(len(g["boxes"]) for g in gts)
print("objects:", n_gt, "raw detections:", sum(len(d["boxes"]) for d in raw),
      "after NMS:", sum(len(d["boxes"]) for d in clean))
for name, dets in [("raw", raw), ("after NMS", clean)]:
    print(f"{name:>9}: mAP@0.5 = {mean_average_precision(dets, gts, 0.5):.3f}")
```

Expected output:

```text
objects: 161 raw detections: 517 after NMS: 254
      raw: mAP@0.5 = 0.699
after NMS: mAP@0.5 = 0.829
```

Without NMS every duplicate is a false positive, and duplicates of high-scoring objects sit high in the ranking, which drags precision down. NMS is part of the detector, not an optional extra.

Now look inside the metric for one class, and at stricter IoU thresholds:

```python
c = 0
scores_c, tp_c, n_c = [], [], 0
for d, g in zip(clean, gts):
    dm, gm = d["labels"] == c, g["labels"] == c
    s, tp = match_detections(d["boxes"][dm], d["scores"][dm], g["boxes"][gm], 0.5)
    scores_c.append(s); tp_c.append(tp); n_c += int(gm.sum())
order = np.argsort(-np.concatenate(scores_c), kind="stable")
tp_c = np.concatenate(tp_c)[order]
prec, rec = precision_recall(tp_c, n_c)
print("class 0: ground truth", n_c, "detections", len(tp_c), "true positives", int(tp_c.sum()))
print("first 8 detections TP?", tp_c[:8].astype(int).tolist())
print(f"final precision {prec[-1]:.3f}, final recall {rec[-1]:.3f}")
for m in ["raw", "all-point", "101-point"]:
    print(f"AP ({m}): {average_precision(tp_c, n_c, m):.4f}")

thresholds = np.arange(0.5, 0.96, 0.05)
per_t = [mean_average_precision(clean, gts, t) for t in thresholds]
print("mAP at IoU 0.50, 0.75, 0.95:", [round(per_t[i], 3) for i in (0, 5, 9)])
print(f"COCO-style mAP@[.5:.95] = {np.mean(per_t):.3f}")
```

Expected output:

```text
class 0: ground truth 74 detections 123 true positives 68
first 8 detections TP? [1, 1, 1, 1, 1, 1, 1, 1]
final precision 0.553, final recall 0.919
AP (raw): 0.8656
AP (all-point): 0.8673
AP (101-point): 0.8609
mAP at IoU 0.50, 0.75, 0.95: [0.829, 0.255, 0.0]
COCO-style mAP@[.5:.95] = 0.387
```

Recall stops at 0.919 because some objects were never detected (each is missed with probability 0.1): no score threshold can recover a missed object, so AP can never exceed the final recall. The all-point AP is never below the raw sum, because smoothing replaces each precision by a maximum; the 101-point version samples the smoothed curve on a grid and can land slightly on either side. Our fake boxes have 10% jitter, which is fine at IoU 0.5 but almost never good enough at 0.95. That is exactly what the COCO average is designed to expose.

### Step 5: a tiny U-Net

Each 32×32 image contains one disc or square under heavy noise (standard deviation 0.6 against a signal of 1). The label is the object's mask. We train the U-Net with and without its skip connections, for the same 15 epochs.

```python
x_train, y_train = make_shapes(400, seed=0)
x_test, y_test = make_shapes(200, seed=1)
results = {}
for skips in (True, False):
    torch.manual_seed(0)
    net = TinyUNet(n_classes=2, skips=skips)
    losses = train_segmenter(net, x_train, y_train, epochs=15)
    with torch.no_grad():
        pred = net(x_test).argmax(dim=1).numpy()
    truth = y_test.numpy()
    results[skips] = pred
    n_params = sum(p.numel() for p in net.parameters())
    iou_obj, iou_bg = mask_iou(pred == 1, truth == 1), mask_iou(pred == 0, truth == 0)
    print(f"skips={skips!s:>5}: {n_params} parameters, final loss {losses[-1]:.3f}, "
          f"object IoU {iou_obj:.3f}, mean IoU {(iou_obj + iou_bg) / 2:.3f}, "
          f"Dice {dice(pred == 1, truth == 1):.3f}")
```

Expected output:

```text
skips= True: 29330 parameters, final loss 0.028, object IoU 0.929, mean IoU 0.958, Dice 0.963
skips=False: 26450 parameters, final loss 0.038, object IoU 0.890, mean IoU 0.935, Dice 0.942
```

IoU here is computed over all test pixels at once (the standard way to score a dataset). "Object IoU" scores the object class alone; the mean IoU of the table in the Intuition section averages it with the background class, which is easy and pulls the number up. The no-skip model is also about 10% smaller, because its decoder blocks take fewer input channels, so this compares two designs, not two models of equal size. Without skips, the decoder only sees the 8×8 bottleneck and must guess the exact boundary; with skips it can copy the precise edges from the full-resolution encoder. Check the Dice-IoU identity on the first line: 2 · 0.929 / 1.929 ≈ 0.963.

### Step 6: a classifier becomes a fully convolutional network

`DigitNet` classifies 8×8 digits: two 3×3 convolutions (8 and 16 channels, no padding, no pooling) leave a 16×4×4 map, then a dense layer gives 10 logits. `to_fully_convolutional` turns that dense layer into a 4×4 convolution by reshaping its weights. We train the classifier, paste three test digits on a blank 24×24 canvas, and compare the score map with the classifier run on every 8×8 crop.

```python
import numpy as np
import torch
torch.set_num_threads(1)   # one thread keeps trained numbers identical across machines
from sklearn.datasets import load_digits
from fully_conv import (train_digitnet, to_fully_convolutional, sliding_scores, make_canvas,
                        macs_per_window, macs_sliding, macs_fcn)

X, y = load_digits(return_X_y=True)
X = X / 16
net = train_digitnet(X[:1400], y[:1400])
test_x = torch.tensor(X[1400:], dtype=torch.float32).view(-1, 1, 8, 8)
print(f"classifier test accuracy: {(net(test_x).argmax(1).numpy() == y[1400:]).mean():.3f}")

fcn = to_fully_convolutional(net).eval()
positions = [(2, 3), (10, 14), (14, 2)]
canvas = make_canvas(X[1400:1403], positions, size=24)
with torch.no_grad():
    score_map = fcn(canvas[None])[0]
    slid = sliding_scores(net, canvas)
    both = [m.double() for m in (net, fcn)]            # same check in float64
    diff64 = (both[1](canvas[None].double())[0] - sliding_scores(net, canvas.double())).abs().max().item()
print("score map shape:", tuple(score_map.shape), "(classes, 24-8+1, 24-8+1)")
print(f"max |FCN - sliding crops|: {(score_map - slid).abs().max().item():.1e} (float32), {diff64:.1e} (float64)")
for (r, c), label in zip(positions, y[1400:1403]):
    print(f"window at {(r, c)}: true digit {label}, FCN says {score_map[:, r, c].argmax().item()}")
print(f"multiplies: sliding crops {macs_sliding(net, 24, 24):,}, FCN {macs_fcn(net, 24, 24):,}, "
      f"ratio {macs_sliding(net, 24, 24) / macs_fcn(net, 24, 24):.1f}x ({17 * 17} windows x {macs_per_window(net):,} each)")
```

Expected output:

```text
classifier test accuracy: 0.935
score map shape: (10, 17, 17) (classes, 24-8+1, 24-8+1)
max |FCN - sliding crops|: 2.5e-05 (float32), 4.3e-14 (float64)
window at (2, 3): true digit 2, FCN says 2
window at (10, 14): true digit 8, FCN says 8
window at (14, 2): true digit 2, FCN says 2
multiplies: sliding crops 6,815,776, FCN 1,235,488, ratio 5.5x (289 windows x 23,584 each)
```

The map is exactly the sliding-window answer (to rounding error: float32 sums in a different order), and at the three pasted positions it reads the right digit. It costs 5.5 times fewer multiplications on this small canvas, and the ratio grows with the image because each convolution output is computed once, however many crops contain it. The map is 17×17 because there are that many 8×8 windows in a 24×24 image; with pooling or strides the windows would shift by the stride instead of one pixel.

### Step 7: Hungarian matching and the set loss

First the pieces, checked against brute force, then a toy of what training does. `pairwise_giou` gives IoU minus the fraction of the enclosing box that neither box covers, `matching_cost` builds the cost matrix above, and `hungarian` solves the assignment.

```python
import itertools
from set_prediction import pairwise_giou, matching_cost, hungarian, brute_force_cost, set_loss, fit_free_queries

a = torch.tensor([[0.0, 0, 4, 4]])
others = torch.tensor([[1.0, 1, 3, 3], [2, 2, 6, 6], [10, 10, 14, 14], [40, 40, 44, 44]])
print("nested box (1,1,3,3) inside (0,0,4,4): GIoU =", round(pairwise_giou(a, others)[0, 0].item(), 4), "= IoU =", 4 / 16)
print("GIoU of (0,0,4,4) against boxes (10,10,14,14) and (40,40,44,44):", [round(v, 3) for v in pairwise_giou(a, others)[0, 2:].tolist()])

g = torch.Generator().manual_seed(0)
worst = 0.0
for trial in range(200):
    n, t = 5, int(torch.randint(1, 6, (1,), generator=g))
    cost = torch.randn(n, t, generator=g)
    q, tt = hungarian(cost)
    worst = max(worst, abs(cost[q, tt].sum().item() - brute_force_cost(cost)))
print(f"Hungarian vs brute force over 200 random 5-query problems: largest gap {worst:.1e}")
```

Expected output:

```text
nested box (1,1,3,3) inside (0,0,4,4): GIoU = 0.25 = IoU = 0.25
GIoU of (0,0,4,4) against boxes (10,10,14,14) and (40,40,44,44): [-0.837, -0.983]
Hungarian vs brute force over 200 random 5-query problems: largest gap 6.0e-07
```

Now the loss. Two targets (class 0 and class 2) and four queries, each query a free set of class logits and box coordinates optimised against the set loss with no network in between. This is the whole of DETR's training signal without its Transformer:

```python
tgt_labels = torch.tensor([0, 2])
tgt_boxes = torch.tensor([[0.1, 0.1, 0.4, 0.5], [0.5, 0.5, 0.9, 0.8]])
logits, boxes = fit_free_queries(tgt_labels, tgt_boxes, n_queries=4, n_classes=3, steps=400)
probs = logits.softmax(-1)
names = ["class 0", "class 1", "class 2", "no object"]
q, t = hungarian(matching_cost(logits, boxes, tgt_labels, tgt_boxes))
for i in range(4):
    j = dict(zip(q, t)).get(i)
    print(f"query {i}: {names[probs[i].argmax()]:>9} (p = {probs[i].max():.2f})  matched to target {j}")
print("set loss before permuting the queries:", round(set_loss(logits, boxes, tgt_labels, tgt_boxes).item(), 4))
perm = torch.tensor([2, 0, 3, 1])
print("set loss after permuting the queries :", round(set_loss(logits[perm], boxes[perm], tgt_labels, tgt_boxes).item(), 4))
print("predicted box of the class-0 query:", [round(v, 2) for v in boxes[probs[:, 0].argmax()].tolist()])
```

Expected output:

```text
query 0: no object (p = 1.00)  matched to target None
query 1: no object (p = 0.99)  matched to target None
query 2:   class 2 (p = 1.00)  matched to target 1
query 3:   class 0 (p = 0.99)  matched to target 0
set loss before permuting the queries: 0.1961
set loss after permuting the queries : 0.1961
predicted box of the class-0 query: [0.1, 0.1, 0.39, 0.5]
```

Two queries each took one object and the other two learned "no object": there are no duplicate boxes to remove, which is why the architecture needs no NMS. The loss does not change when the queries are permuted, because the matching undoes the permutation (a set has no order).

### Step 8: SORT on synthetic moving boxes

Three boxes move with constant velocity for 40 frames, two of them on crossing paths; each detection is the true box plus Gaussian noise of 0.5 pixels. `Sort` confirms a track after 3 hits and deletes it after 3 consecutive misses. We count **identity switches** (an object's track id changes) and distinct ids (3 is perfect) on four versions of the scene: clean, with 10% of detections randomly dropped, with object 1 hidden for 2 frames while it crosses another object, and hidden for 5 frames.

```python
from sort_tracking import KalmanBox, make_scenario, run_tracker, count_id_switches

print(f"{'scenario':>22} {'id switches':>12} {'track ids':>10}")
for name, kw in [("clean", {}), ("10% dropouts", dict(dropout=0.1)),
                 ("2-frame occlusion", dict(occlusion=(15, 16))), ("5-frame occlusion", dict(occlusion=(15, 19)))]:
    gt, dets = make_scenario(40, seed=0, **kw)
    sw, n_ids = count_id_switches(gt, run_tracker(dets))
    print(f"{name:>22} {sw:>12} {n_ids:>10}")

kf = KalmanBox(np.array([0.0, 0, 10, 10]))
for step in range(1, 6):
    kf.predict()
    kf.update(np.array([2.0 * step, 1.0 * step, 10 + 2.0 * step, 10 + 1.0 * step]))
print("after 5 frames of motion (2, 1) per frame, estimated velocity:", np.round(kf.x[4:], 2), "| position uncertainty:", round(kf.P[0, 0], 2))
```

Expected output:

```text
              scenario  id switches  track ids
                 clean            0          3
          10% dropouts            0          3
     2-frame occlusion            0          3
     5-frame occlusion            1          4
after 5 frames of motion (2, 1) per frame, estimated velocity: [2. 1.] | position uncertainty: 0.57
```

SORT keeps all three identities through noise, random dropouts and a 2-frame occlusion: the Kalman prediction carries each track across the gap and the box reappears where it was predicted. A 5-frame occlusion outlasts the 3-miss patience: the track is deleted, and when the object reappears a new id is born (one switch, four ids). A longer patience would bridge it but also keeps dead tracks alive longer; this is where DeepSORT's appearance embedding helps, since it can recognise the same object after a long gap. In the last line the filter, starting with unknown velocity, learns (2, 1) per frame after five measurements, and its position variance (0.57) is already below the measurement variance of 1, because the filter combines the measurements with its motion model.

## Use it

**IoU and NMS in libraries.** `torchvision.ops` has `box_iou`, `nms` and `batched_nms` (class-wise NMS done with one call), all in corner format. torchvision is not in this book's requirements, so the comparison is shown but not run:

```python
# no-run
import torch
from torchvision.ops import batched_nms, box_iou, nms

assert torch.allclose(box_iou(torch.tensor(A, dtype=torch.float), torch.tensor(B, dtype=torch.float)),
                      torch.tensor(box_iou(A, B), dtype=torch.float))
assert nms(torch.tensor(boxes), torch.tensor(scores), 0.5).tolist() == keep.tolist()
```

**AP versus scikit-learn.** `sklearn.metrics.average_precision_score(y_true, y_score)` computes the *raw* sum Σ (R_k − R_{k−1}) P_k, but its recall is TP / (number of positives *in the list it was given*). It never sees the objects the detector missed. So it agrees with our raw AP only after multiplying by the fraction of objects that were detected at all:

```python
from sklearn.metrics import average_precision_score

sk = average_precision_score(tp_c.astype(int), np.arange(len(tp_c), 0, -1))
print(f"sklearn {sk:.4f} x detected fraction {tp_c.sum() / n_c:.4f} = {sk * tp_c.sum() / n_c:.4f}")
print(f"ours (raw):                                {average_precision(tp_c, n_c, 'raw'):.4f}")
```

Expected output:

```text
sklearn 0.9420 x detected fraction 0.9189 = 0.8656
ours (raw):                                0.8656
```

This is why you should never score a detector with a generic classification AP function: missed objects silently disappear. Use the evaluator of your benchmark (for COCO, `pycocotools`; in PyTorch, `torchmetrics.detection.MeanAveragePrecision`) and check its conventions.

**A classical baseline for segmentation.** Before training a network, try the obvious: blur away the noise, then threshold.

```python
from scipy import ndimage

smoothed = np.stack([ndimage.gaussian_filter(img[0].numpy(), sigma=1.5) for img in x_test])
baseline = smoothed > 0.5
print(f"blur + threshold IoU: {mask_iou(baseline, y_test.numpy() == 1):.3f}")
```

Expected output:

```text
blur + threshold IoU: 0.896
```

The baseline matches the U-Net without skips and loses to the real U-Net, which learned a filter that removes noise while keeping corners sharp. On real images (overlapping objects, textures, lighting) the gap is far larger, but a baseline tells you what the network actually adds.

## Common mistakes

- **Mixing box formats.** (x1, y1, x2, y2) vs (x, y, w, h) vs centre format, and pixel vs normalised [0, 1] coordinates. Draw a few predicted boxes on the image before trusting any metric.
- **Running NMS across classes.** A dog box can suppress an overlapping person box. Run NMS per class (`batched_nms`), unless you want class-agnostic suppression on purpose.
- **Comparing mAP numbers from different definitions.** VOC mAP@0.5 and COCO mAP@[.5:.95] differ by a lot (0.829 vs 0.387 in Step 4). Always say which one.
- **Scoring detection with a classification AP.** As shown above, it ignores missed objects and overstates performance.
- **Evaluating segmentation with pixel accuracy.** If 90% of pixels are background, predicting "background" everywhere scores 0.9 accuracy and 0 IoU for the object class. Report per-class IoU.

## Summary

- IoU = intersection / union of two boxes or masks; IoU ≥ 0.5 is the classic "correct detection" bar.
- Greedy NMS keeps the top-scoring box and drops others that overlap it above a threshold; run it per class.
- Anchors are reference boxes at every feature-map cell; the network predicts scale-free offsets (tx, ty, tw, th) relative to them.
- AP is the area under the precision-recall curve of score-sorted detections; mAP averages over classes, COCO also over IoU thresholds 0.5 to 0.95.
- Segmentation is per-pixel classification; U-Net's skip connections bring back the spatial detail lost by pooling.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Girshick, R., Donahue, J., Darrell, T., Malik, J. (2014). Rich feature hierarchies for accurate object detection and semantic segmentation. *CVPR 2014*. https://arxiv.org/abs/1311.2524
- Ren, S., He, K., Girshick, R., Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. *Advances in Neural Information Processing Systems 28*. https://arxiv.org/abs/1506.01497
- Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). You Only Look Once: Unified, real-time object detection. *CVPR 2016*. https://arxiv.org/abs/1506.02640
- Long, J., Shelhamer, E., Darrell, T. (2015). Fully convolutional networks for semantic segmentation. *CVPR 2015*. https://arxiv.org/abs/1411.4038
- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*, LNCS 9351, 234–241. https://arxiv.org/abs/1505.04597
- He, K., Gkioxari, G., Dollár, P., Girshick, R. (2017). Mask R-CNN. *ICCV 2017*. https://arxiv.org/abs/1703.06870
- Everingham, M., Van Gool, L., Williams, C. K. I., Winn, J., Zisserman, A. (2010). The PASCAL Visual Object Classes (VOC) challenge. *International Journal of Computer Vision*, 88(2), 303–338. https://doi.org/10.1007/s11263-009-0275-4
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *ECCV 2014*. https://arxiv.org/abs/1405.0312
- Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., Zagoruyko, S. (2020). End-to-end object detection with transformers. *ECCV 2020*. https://arxiv.org/abs/2005.12872
- Bewley, A., Ge, Z., Ott, L., Ramos, F., Upcroft, B. (2016). Simple online and realtime tracking. *ICIP 2016*. https://arxiv.org/abs/1602.00763
- Wojke, N., Bewley, A., Paulus, D. (2017). Simple online and realtime tracking with a deep association metric. *ICIP 2017*. https://arxiv.org/abs/1703.07402
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2, 83-97.
- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering* 82(1), 35-45.
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 12 (object detection, segmentation).
