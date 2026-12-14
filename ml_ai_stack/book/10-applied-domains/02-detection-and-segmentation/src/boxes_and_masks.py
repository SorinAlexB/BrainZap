"""Object detection and segmentation building blocks from scratch (chapter 10.2).

Boxes are NumPy arrays in (x1, y1, x2, y2) "corner" format with x2 > x1, y2 > y1.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------- boxes
def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of each box, shape (N,)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union, shape (len(a), len(b))."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return inter / union


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """Greedy non-maximum suppression. Return indices of kept boxes, highest score first."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return np.array(keep, dtype=int)


# ---------------------------------------------------------------- anchors
def make_anchors(feat_h: int, feat_w: int, stride: float,
                 sizes=(32.0,), ratios=(0.5, 1.0, 2.0)) -> np.ndarray:
    """Anchor boxes centred on every feature-map cell, shape (feat_h*feat_w*A, 4).

    For size s and aspect ratio r = height / width, the anchor has area s^2,
    width s / sqrt(r) and height s * sqrt(r). The A = len(sizes)*len(ratios)
    anchors of one cell are consecutive.
    """
    shapes = []
    for s in sizes:
        for r in ratios:
            shapes.append((s / np.sqrt(r), s * np.sqrt(r)))
    shapes = np.array(shapes)                                      # (A, 2) = (w, h)
    cy, cx = np.meshgrid((np.arange(feat_h) + 0.5) * stride,
                         (np.arange(feat_w) + 0.5) * stride, indexing="ij")
    centres = np.stack([cx.ravel(), cy.ravel()], axis=1)           # (H*W, 2)
    c = centres[:, None, :]
    half = shapes[None, :, :] / 2
    out = np.concatenate([c - half, c + half], axis=2)             # (H*W, A, 4)
    return out.reshape(-1, 4)


def encode_boxes(gt: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Regression targets (tx, ty, tw, th) of each gt box relative to its anchor (Faster R-CNN)."""
    gt, anchors = np.asarray(gt, float), np.asarray(anchors, float)
    wa, ha = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    xa, ya = anchors[:, 0] + wa / 2, anchors[:, 1] + ha / 2
    w, h = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    x, y = gt[:, 0] + w / 2, gt[:, 1] + h / 2
    return np.stack([(x - xa) / wa, (y - ya) / ha, np.log(w / wa), np.log(h / ha)], axis=1)


def decode_boxes(deltas: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Inverse of encode_boxes: turn (tx, ty, tw, th) back into corner boxes."""
    deltas, anchors = np.asarray(deltas, float), np.asarray(anchors, float)
    wa, ha = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    xa, ya = anchors[:, 0] + wa / 2, anchors[:, 1] + ha / 2
    x, y = deltas[:, 0] * wa + xa, deltas[:, 1] * ha + ya
    w, h = np.exp(deltas[:, 2]) * wa, np.exp(deltas[:, 3]) * ha
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


def label_anchors(anchors: np.ndarray, gt: np.ndarray, pos_iou: float = 0.7,
                  neg_iou: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """RPN-style anchor labels: 1 positive, 0 negative, -1 ignored; and the matched gt index.

    An anchor is positive if its best IoU with any gt box is >= pos_iou, or if
    it is the best anchor for some gt box (so every object gets at least one).
    It is negative if its best IoU is < neg_iou, and ignored otherwise.
    """
    iou = box_iou(anchors, gt)                       # (A, G)
    best_gt = iou.argmax(axis=1)
    best_iou = iou.max(axis=1)
    labels = np.full(len(anchors), -1, dtype=int)
    labels[best_iou < neg_iou] = 0
    labels[best_iou >= pos_iou] = 1
    for g in range(gt.shape[0]):
        a = iou[:, g].argmax()
        labels[a] = 1
        best_gt[a] = g
    return labels, best_gt


# ---------------------------------------------------------------- mAP
def match_detections(det_boxes, det_scores, gt_boxes, iou_threshold: float = 0.5):
    """Greedy matching in score order. Return (scores sorted descending, is_true_positive).

    A detection is a true positive if its best-overlapping, not yet matched gt
    box has IoU >= threshold. Each gt box can be matched at most once, so a
    duplicate detection of an already found object is a false positive.
    """
    order = np.argsort(-np.asarray(det_scores), kind="stable")
    det_boxes = np.asarray(det_boxes, float).reshape(-1, 4)[order]
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    used = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(det_boxes), dtype=bool)
    if len(gt_boxes):
        ious = box_iou(det_boxes, gt_boxes)
        for k in range(len(det_boxes)):
            cand = np.where(~used, ious[k], -1.0)
            j = cand.argmax()
            if cand[j] >= iou_threshold:
                tp[k], used[j] = True, True
    return np.asarray(det_scores)[order], tp


def precision_recall(tp_sorted: np.ndarray, n_gt: int) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall after each detection, detections already sorted by score."""
    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(~tp_sorted)
    return tp_cum / np.maximum(tp_cum + fp_cum, 1), tp_cum / max(n_gt, 1)


def average_precision(tp_sorted: np.ndarray, n_gt: int, method: str = "all-point") -> float:
    """Area under the precision-recall curve.

    "all-point": precision is first made monotone (each value replaced by the
    maximum precision at any higher recall), then summed over the recall steps.
    This is the PASCAL VOC rule used since 2010. "101-point": the monotone
    precision is averaged at recall 0, 0.01, ..., 1, as in COCO. "raw": sum of
    (recall step) x precision with no smoothing, as in sklearn.
    """
    if n_gt == 0:
        return float("nan")
    prec, rec = precision_recall(np.asarray(tp_sorted, bool), n_gt)
    if method == "raw":
        return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    p = np.concatenate([[0.0], prec, [0.0]])
    r = np.concatenate([[0.0], rec, [1.0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    if method == "all-point":
        steps = np.flatnonzero(r[1:] != r[:-1])
        return float(np.sum((r[steps + 1] - r[steps]) * p[steps + 1]))
    if method == "101-point":
        grid = np.linspace(0, 1, 101)
        idx = np.searchsorted(r[1:-1], grid, side="left")   # first detection reaching each recall
        vals = np.where(idx < len(prec), p[1:-1][np.minimum(idx, len(prec) - 1)], 0.0)
        return float(vals.mean())
    raise ValueError(f"unknown method {method!r}")


def mean_average_precision(dets: list[dict], gts: list[dict], iou_threshold: float = 0.5,
                           method: str = "all-point") -> float:
    """mAP over classes and images.

    dets: one dict per image with "boxes" (N, 4), "scores" (N,), "labels" (N,).
    gts:  one dict per image with "boxes" (M, 4), "labels" (M,).
    Detections of a class are pooled over all images before sorting by score.
    """
    classes = sorted({int(c) for g in gts for c in g["labels"]})
    aps = []
    for c in classes:
        scores, tps, n_gt = [], [], 0
        for d, g in zip(dets, gts):
            dm, gm = np.asarray(d["labels"]) == c, np.asarray(g["labels"]) == c
            n_gt += int(gm.sum())
            s, tp = match_detections(np.asarray(d["boxes"])[dm], np.asarray(d["scores"])[dm],
                                     np.asarray(g["boxes"])[gm], iou_threshold)
            scores.append(s)
            tps.append(tp)
        s, tp = np.concatenate(scores), np.concatenate(tps)
        order = np.argsort(-s, kind="stable")
        aps.append(average_precision(tp[order], n_gt, method))
    return float(np.mean(aps))


def random_scene(rng: np.random.Generator, n_objects: int, size: float = 100.0,
                 n_classes: int = 2) -> dict:
    """Ground truth for one synthetic image: random boxes 10-40 px wide and their labels."""
    wh = rng.uniform(10, 40, size=(n_objects, 2))
    xy = rng.uniform(0, size - wh)
    return {"boxes": np.concatenate([xy, xy + wh], axis=1),
            "labels": rng.integers(0, n_classes, n_objects)}


def fake_detector(gt: dict, rng: np.random.Generator, jitter: float = 0.1,
                  miss_prob: float = 0.1, dup_per_object: int = 2, n_false: int = 2,
                  size: float = 100.0) -> dict:
    """Imitate a raw detector's output: for each object, several jittered boxes
    (before NMS a detector fires many times around each object), some misses,
    and some confident-looking false positives on background.
    """
    boxes, scores, labels = [], [], []
    for b, c in zip(gt["boxes"], gt["labels"]):
        if rng.random() < miss_prob:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        for k in range(1 + dup_per_object):
            noise = rng.normal(0, jitter, 4) * np.array([w, h, w, h])
            boxes.append(b + noise)
            scores.append(rng.uniform(0.5, 1.0) * (0.9 ** k))
            labels.append(c)
    for _ in range(n_false):
        fb = random_scene(rng, 1, size)["boxes"][0]
        boxes.append(fb)
        scores.append(rng.uniform(0.1, 0.8))
        labels.append(rng.integers(0, 2))
    return {"boxes": np.array(boxes).reshape(-1, 4), "scores": np.array(scores),
            "labels": np.array(labels, dtype=int)}


# ---------------------------------------------------------------- segmentation
def mask_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """IoU (Jaccard index) of two boolean masks. Two empty masks give 1."""
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    union = np.logical_or(pred, target).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, target).sum() / union)


def dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice coefficient 2|A n B| / (|A| + |B|) of two boolean masks. Two empty masks give 1."""
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    total = pred.sum() + target.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(pred, target).sum() / total)


def make_shapes(n: int, size: int = 32, seed: int = 0, noise: float = 0.6):
    """Noisy images with one disc or one square each, plus the binary foreground mask.

    Returns (images (n, 1, size, size) float32, masks (n, size, size) int64,
    1 = object pixel, 0 = background).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    images = np.zeros((n, 1, size, size), np.float32)
    masks = np.zeros((n, size, size), np.int64)
    for i in range(n):
        r = rng.integers(4, 10)
        cy, cx = rng.integers(r, size - r, size=2)
        if rng.random() < 0.5:
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        else:
            m = (np.abs(yy - cy) <= r - 1) & (np.abs(xx - cx) <= r - 1)
        masks[i][m] = 1
        images[i, 0][m] = 1.0
    images += noise * rng.standard_normal(images.shape).astype(np.float32)
    return torch.tensor(images), torch.tensor(masks)


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU())


class TinyUNet(nn.Module):
    """A two-level U-Net: encoder, bottleneck, decoder with skip connections, per-pixel logits."""

    def __init__(self, n_classes: int = 2, width: int = 8, skips: bool = True):
        super().__init__()
        self.skips = skips
        k = 2 if skips else 1
        self.enc1, self.enc2 = _block(1, width), _block(width, 2 * width)
        self.pool = nn.MaxPool2d(2)
        self.bottom = _block(2 * width, 4 * width)
        self.up2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2)
        self.dec2 = _block(k * 2 * width, 2 * width)
        self.up1 = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
        self.dec1 = _block(k * width, width)
        self.out = nn.Conv2d(width, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)                     # full resolution
        e2 = self.enc2(self.pool(e1))         # 1/2
        b = self.bottom(self.pool(e2))        # 1/4
        d2 = self.up2(b)                      # back to 1/2
        d2 = self.dec2(torch.cat([d2, e2], 1) if self.skips else d2)
        d1 = self.up1(d2)                     # back to full
        d1 = self.dec1(torch.cat([d1, e1], 1) if self.skips else d1)
        return self.out(d1)                   # (N, n_classes, H, W)


def train_segmenter(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 10,
                    lr: float = 3e-3, batch_size: int = 32, seed: int = 0) -> list[float]:
    """Per-pixel cross-entropy with Adam. Return mean loss per epoch."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    hist = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=gen)
        tot = 0.0
        for s in range(0, len(x), batch_size):
            idx = perm[s:s + batch_size]
            loss = loss_fn(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(x))
    return hist
