"""SORT: simple online and realtime tracking (chapter 10.2).

Boxes are (x1, y1, x2, y2). Each track has a constant-velocity Kalman filter on the state
(cx, cy, w, h, vx, vy); detections are matched to the predicted boxes by IoU with the Hungarian algorithm.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from boxes_and_masks import box_iou


def to_z(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def to_box(x: np.ndarray) -> np.ndarray:
    cx, cy, w, h = x[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBox:
    """x = (cx, cy, w, h, vx, vy); measurement z = (cx, cy, w, h). Transition F adds the velocity to the centre."""

    F = np.eye(6) + np.diag(np.ones(2), 4)           # cx += vx, cy += vy
    H = np.hstack([np.eye(4), np.zeros((4, 2))])

    def __init__(self, box: np.ndarray, q: float = 0.05, r: float = 1.0):
        self.x = np.concatenate([to_z(box), np.zeros(2)])
        self.P = np.diag([r, r, r, r, 100.0, 100.0])           # velocity unknown: large variance
        self.Q = np.eye(6) * q
        self.R = np.eye(4) * r

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return to_box(self.x)

    def update(self, box: np.ndarray) -> None:
        z = to_z(box)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P


def associate(pred: np.ndarray, det: np.ndarray, iou_min: float = 0.3):
    """Hungarian assignment on -IoU; pairs below iou_min are rejected. Returns (matches, unmatched_pred, unmatched_det)."""
    if len(pred) == 0 or len(det) == 0:
        return [], list(range(len(pred))), list(range(len(det)))
    iou = box_iou(pred, det)
    r, c = linear_sum_assignment(-iou)
    matches = [(i, j) for i, j in zip(r, c) if iou[i, j] >= iou_min]
    mi, mj = {i for i, _ in matches}, {j for _, j in matches}
    return matches, [i for i in range(len(pred)) if i not in mi], [j for j in range(len(det)) if j not in mj]


class Track:
    _next_id = 1

    def __init__(self, box: np.ndarray, track_id: int):
        self.kf = KalmanBox(box)
        self.id = track_id
        self.hits, self.misses, self.age = 1, 0, 0


class Sort:
    """Tracker. A track is *confirmed* (reported) after min_hits matches and deleted after max_misses
    consecutive frames without a match."""

    def __init__(self, min_hits: int = 3, max_misses: int = 3, iou_min: float = 0.3):
        self.min_hits, self.max_misses, self.iou_min = min_hits, max_misses, iou_min
        self.tracks: list[Track] = []
        self.frame = 0
        self._ids = 0

    def step(self, detections: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """Process one frame of detections (n, 4); returns [(track id, box)] for confirmed tracks."""
        self.frame += 1
        detections = np.asarray(detections, dtype=float).reshape(-1, 4)
        preds = np.array([t.kf.predict() for t in self.tracks]).reshape(-1, 4)
        matches, _, new = associate(preds, detections, self.iou_min)
        matched = set()
        for i, j in matches:
            t = self.tracks[i]
            t.kf.update(detections[j])
            t.hits += 1
            t.misses = 0
            matched.add(i)
        for i, t in enumerate(self.tracks):
            if i not in matched:
                t.misses += 1
        for j in new:                                           # birth
            self._ids += 1
            self.tracks.append(Track(detections[j], self._ids))
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]   # death
        out = []
        for t in self.tracks:
            if t.misses == 0 and (t.hits >= self.min_hits or self.frame <= self.min_hits):
                out.append((t.id, to_box(t.kf.x)))
        return out


def make_scenario(n_frames: int = 40, seed: int = 0, dropout: float = 0.0, occlusion: tuple[int, int] | None = None,
                  noise: float = 0.5):
    """Three boxes moving with constant velocity (two cross paths). Returns (gt, dets): per frame an (3, 4)
    array of true boxes and a list of detected boxes with the object index they came from.

    dropout: probability that a detection is missing in a frame; occlusion: (first, last) frames where
    object 1 is never detected."""
    rng = np.random.default_rng(seed)
    start = np.array([[10.0, 10.0], [10.0, 80.0], [90.0, 50.0]])
    vel = np.array([[2.0, 1.2], [2.0, -1.2], [-1.5, 0.0]])
    size = np.array([[12.0, 12.0], [14.0, 10.0], [10.0, 14.0]])
    gt, dets = [], []
    for f in range(n_frames):
        c = start + vel * f
        boxes = np.concatenate([c - size / 2, c + size / 2], 1)
        gt.append(boxes)
        frame = []
        for k in range(3):
            if rng.random() < dropout or (occlusion and occlusion[0] <= f <= occlusion[1] and k == 1):
                continue
            frame.append((k, boxes[k] + rng.normal(0, noise, 4)))
        dets.append(frame)
    return gt, dets


def run_tracker(dets, tracker: Sort | None = None):
    """Feed a scenario to a tracker; returns per frame the list of (track id, box)."""
    tracker = tracker or Sort()
    return [tracker.step(np.array([b for _, b in frame]).reshape(-1, 4)) for frame in dets]


def count_id_switches(gt, outputs, iou_min: float = 0.3):
    """(id switches, number of distinct track ids): each output box is assigned to the best-overlapping true object;
    a switch is counted when an object's assigned track id differs from the last id it had."""
    last, switches, ids = {}, 0, set()
    for g, out in zip(gt, outputs):
        for tid, box in out:
            ids.add(tid)
            iou = box_iou(box[None], g)[0]
            k = int(iou.argmax())
            if iou[k] < iou_min:
                continue
            if k in last and last[k] != tid:
                switches += 1
            last[k] = tid
    return switches, len(ids)
