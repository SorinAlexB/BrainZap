"""Reference solutions for the chapter 10.2 exercises.

Exercise 1 (by hand). (0, 0, 10, 10) and (5, 0, 15, 10): intersection is the
5 x 10 strip (5, 0, 10, 10), area 50; union 100 + 100 - 50 = 150; IoU = 1/3.
Converting formats does not change IoU because the boxes are the same sets.

Exercise 2. Comparing two formulas you wrote can repeat the same mistake twice
(for example forgetting to clip negative widths to 0). Counting pixels uses a
different principle, so an agreement on random boxes is real evidence.

Exercise 4 (Step 2 example, threshold 0.3). All five boxes survive, in the
order 0, 3, 2, 4, 1 with scores 0.9, 0.85, 0.1244, 0.1229, 0.0282: the two
cluster leaders keep their scores and the duplicates are pushed far down the
ranking instead of being deleted, so they cost little precision but can still
be recovered if they were in fact a second object.

Exercise 6 (SORT patience). With object 1 hidden for 5 frames, any max_misses below 5 deletes
its track, so a new id is born when it reappears (one identity switch); max_misses of 5 or more
bridges the gap. The price of a large patience is that tracks of objects that really left
stay alive, keep drifting on their last velocity, and can steal a later detection.

Exercise 5 (when to use Dice). Dice is popular when the object covers a tiny
fraction of the image (medical lesions), because cross-entropy is dominated by
the many easy background pixels, while Dice only looks at the overlap with the
object. Many segmenters add the two losses.
"""
from __future__ import annotations

import numpy as np
import torch

from boxes_and_masks import box_area, box_iou


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """(x, y, w, h) with (x, y) the top-left corner -> (x1, y1, x2, y2)."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], axis=1)


def iou_by_pixels(a, b, size: int = 64) -> float:
    """IoU of two integer boxes by counting covered unit pixels on a grid (an independent check)."""
    grid_a = np.zeros((size, size), bool)
    grid_b = np.zeros((size, size), bool)
    grid_a[int(a[1]):int(a[3]), int(a[0]):int(a[2])] = True
    grid_b[int(b[1]):int(b[3]), int(b[0]):int(b[2])] = True
    return float((grid_a & grid_b).sum() / (grid_a | grid_b).sum())


def giou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Generalized IoU (Rezatofighi et al. 2019): IoU - |C minus (A u B)| / |C|, C the smallest enclosing box.

    It lies in (-1, 1], equals IoU when the union fills C, and still gives a
    useful signal (how far apart) when the boxes do not overlap.
    """
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    iou = box_iou(a, b)
    inter_w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    inter_h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter_w * inter_h
    cw = np.maximum(a[:, None, 2], b[None, :, 2]) - np.minimum(a[:, None, 0], b[None, :, 0])
    ch = np.maximum(a[:, None, 3], b[None, :, 3]) - np.minimum(a[:, None, 1], b[None, :, 1])
    c = cw * ch
    return iou - (c - union) / c


def soft_nms_linear(boxes, scores, iou_threshold: float = 0.3, score_floor: float = 1e-3):
    """Soft-NMS with linear decay (Bodla et al. 2017).

    Instead of deleting a box that overlaps the current best by IoU > threshold,
    multiply its score by (1 - IoU). Boxes whose score falls below `score_floor`
    are dropped. Returns (kept indices in selection order, their final scores).
    """
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    s = np.asarray(scores, float).copy()
    remaining = list(range(len(s)))
    keep, final = [], []
    while remaining:
        best = max(remaining, key=lambda i: s[i])
        remaining.remove(best)
        if s[best] < score_floor:
            break
        keep.append(best)
        final.append(s[best])
        for i in remaining:
            o = box_iou(boxes[best], boxes[i])[0, 0]
            if o > iou_threshold:
                s[i] *= 1.0 - o
    return np.array(keep, dtype=int), np.array(final)


def soft_dice_loss(probs: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - soft Dice, with probabilities in place of hard masks: differentiable, used to train segmenters.

    loss = 1 - (2 * sum(p * t) + eps) / (sum(p) + sum(t) + eps)
    """
    inter = (probs * target).sum()
    return 1 - (2 * inter + eps) / (probs.sum() + target.sum() + eps)


def switches_vs_patience(ms, occlusion=(15, 19), n_frames: int = 40, seed: int = 0) -> dict:
    """Identity switches of SORT on the Step 8 scenario with an occlusion, for each max_misses in ms."""
    from sort_tracking import Sort, count_id_switches, make_scenario, run_tracker
    gt, dets = make_scenario(n_frames, seed, occlusion=occlusion)
    return {m: count_id_switches(gt, run_tracker(dets, Sort(max_misses=m)))[0] for m in ms}
