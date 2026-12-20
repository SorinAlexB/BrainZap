"""OCR and document understanding from scratch: synthetic text lines from the digits data, segmentation by
projection profiles, a CRNN trained with CTC, character error rate, deskewing, XY-cut layout analysis with
reading order, and key-value extraction. Chapter 10.9."""
from __future__ import annotations

import re

import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from scipy import ndimage as ndi

BLANK = 10  # CTC blank index; digits are 0-9


# ---------------------------------------------------------------- data: lines of digits
def digit_bank(seed: int = 0):
    """Digits images (8 x 8, values 0-16 scaled to [0, 1]) split into a training and a test bank by index."""
    X, y = load_digits(return_X_y=True)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    imgs = (X / 16.0).reshape(-1, 8, 8)
    half = int(0.7 * len(y))
    return (imgs[idx[:half]], y[idx[:half]]), (imgs[idx[half:]], y[idx[half:]])


def render_line(bank, n_chars: int, rng: np.random.Generator, gap=(1, 3), overlap: bool = False):
    """Concatenate random digits horizontally on a 12-pixel-high strip. Gaps are random widths in `gap`;
    with overlap=True neighbouring digits may touch or overlap by up to 2 columns."""
    imgs, labels = bank
    picks = rng.integers(0, len(labels), n_chars)
    cols = []
    for k, i in enumerate(picks):
        g = int(rng.integers(-2, 1)) if overlap else int(rng.integers(gap[0], gap[1] + 1))
        if k and g > 0:
            cols.append(np.zeros((8, g)))
        glyph = imgs[i]
        if k and g < 0:  # overlap: add the first -g columns onto the previous ones
            prev = np.concatenate(cols, 1)
            prev[:, g:] = np.maximum(prev[:, g:], glyph[:, :-g])
            cols = [prev, glyph[:, -g:]]
        else:
            cols.append(glyph)
    line = np.concatenate(cols, 1)
    line = np.pad(line, ((2, 2), (2, 2)))
    return line, [int(labels[i]) for i in picks]


def make_lines(bank, n: int, seed: int, min_len: int = 3, max_len: int = 6, overlap_frac: float = 0.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(render_line(bank, int(rng.integers(min_len, max_len + 1)), rng, overlap=rng.random() < overlap_frac))
    return out


# ---------------------------------------------------------------- classical OCR: segment then classify
def column_profile(line: np.ndarray, thresh: float = 0.05) -> np.ndarray:
    """Sum of ink in each column; columns above `thresh` contain ink."""
    return line.sum(0) > thresh


def segment_columns(line: np.ndarray, thresh: float = 0.05) -> list[tuple[int, int]]:
    """Runs of inked columns: each run is assumed to be one character."""
    ink = column_profile(line, thresh)
    runs, start = [], None
    for j, v in enumerate(ink):
        if v and start is None:
            start = j
        if not v and start is not None:
            runs.append((start, j))
            start = None
    if start is not None:
        runs.append((start, len(ink)))
    return runs


def crop_to_8x8(line: np.ndarray, a: int, b: int) -> np.ndarray:
    """Cut columns a:b, keep the 8 rows of glyph, and pad or trim to 8 columns, centred."""
    piece = line[2:10, a:b]
    w = piece.shape[1]
    if w >= 8:
        s = (w - 8) // 2
        return piece[:, s:s + 8]
    left = (8 - w) // 2
    return np.pad(piece, ((0, 0), (left, 8 - w - left)))


def segment_and_classify(line: np.ndarray, clf) -> list[int]:
    return [int(clf.predict(crop_to_8x8(line, a, b).reshape(1, -1))[0]) for a, b in segment_columns(line)]


# ---------------------------------------------------------------- metrics
def edit_distance(a, b) -> int:
    """Levenshtein distance: minimum insertions, deletions and substitutions turning a into b."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(preds, refs) -> float:
    """Character error rate: total edit distance divided by total reference length."""
    return sum(edit_distance(p, r) for p, r in zip(preds, refs)) / sum(len(r) for r in refs)


def line_accuracy(preds, refs) -> float:
    return float(np.mean([list(p) == list(r) for p, r in zip(preds, refs)]))


# ---------------------------------------------------------------- CRNN + CTC
class CRNN(nn.Module):
    """Convolutions over the strip, pooling that halves the height twice (12 -> 3) but keeps every column,
    a bidirectional GRU over the columns, and a per-column classifier over 10 digits + blank."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
                                  nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)))
        self.rnn = nn.GRU(32 * 3, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, BLANK + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 12, W) -> log-probabilities (B, W, 11), one frame per input column."""
        f = self.conv(x)                         # (B, 32, 3, W)
        f = f.permute(0, 3, 1, 2).flatten(2)     # (B, W, 96)
        h, _ = self.rnn(f)
        return torch.log_softmax(self.out(h), -1)


def pad_batch(lines):
    W = max(l.shape[1] for l, _ in lines)
    x = torch.zeros(len(lines), 1, 12, W)
    widths = []
    for i, (l, _) in enumerate(lines):
        x[i, 0, :, :l.shape[1]] = torch.tensor(l, dtype=torch.float32)
        widths.append(l.shape[1])
    return x, torch.tensor(widths)


def train_crnn(lines, epochs: int = 10, batch: int = 32, lr: float = 3e-3, seed: int = 0) -> CRNN:
    torch.manual_seed(seed)
    model = CRNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(lines))
        for s in range(0, len(lines), batch):
            chunk = [lines[i] for i in order[s:s + batch]]
            x, widths = pad_batch(chunk)
            logp = model(x).transpose(0, 1)        # (T, B, C) for CTCLoss
            targets = torch.tensor([c for _, lab in chunk for c in lab])
            tlen = torch.tensor([len(lab) for _, lab in chunk])
            loss = ctc(logp, targets, widths, tlen)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def greedy_decode(logp_row: torch.Tensor, width: int) -> list[int]:
    """Best path: argmax per frame, merge repeats, drop blanks."""
    best = logp_row[:width].argmax(-1).tolist()
    out, prev = [], None
    for c in best:
        if c != prev and c != BLANK:
            out.append(c)
        prev = c
    return out


@torch.no_grad()
def crnn_predict(model: CRNN, lines) -> list[list[int]]:
    model.eval()
    x, widths = pad_batch(lines)
    logp = model(x)
    return [greedy_decode(logp[i], int(widths[i])) for i in range(len(lines))]


# ---------------------------------------------------------------- pages: deskew and layout
def make_page(bank, seed: int = 0, cols: int = 2, rows: int = 4, line_len: int = 4):
    """A synthetic page: `cols` columns of `rows` lines each, plus a header line across the top.
    Returns the page and the lines' (top, left, labels) in true reading order: header, then column by column."""
    rng = np.random.default_rng(seed)
    H, W = 30 + rows * 16, 20 + cols * 80
    page = np.zeros((H, W))
    order = []
    hdr, lab = render_line(bank, 6, rng)
    page[4:4 + 12, 10:10 + hdr.shape[1]] = hdr
    order.append((4, 10, lab))
    for c in range(cols):
        for r in range(rows):
            ln, lab = render_line(bank, line_len, rng)
            top, left = 24 + r * 16, 10 + c * 80
            page[top:top + 12, left:left + ln.shape[1]] = ln
            order.append((top, left, lab))
    return page, order


def projection_score(img: np.ndarray, angle: float) -> float:
    """Variance of the row sums after rotating by -angle: text rows aligned with the axes give sharp peaks."""
    rot = ndi.rotate(img, -angle, reshape=False, order=1)
    return float(rot.sum(1).var())


def estimate_skew(img: np.ndarray, angles=np.arange(-10, 10.25, 0.25)) -> float:
    """The angle whose correction maximises the projection-profile variance."""
    scores = [projection_score(img, a) for a in angles]
    return float(angles[int(np.argmax(scores))])


def xy_cut(img: np.ndarray, top: int = 0, left: int = 0, min_row_gap: int = 4, min_col_gap: int = 12,
           thresh: float = 0.05) -> list[tuple[int, int, int, int]]:
    """Recursive XY-cut. Trim the region to its ink, find blank horizontal bands (at least min_row_gap rows)
    and blank vertical bands (at least min_col_gap columns), cut at the middle of the widest band of either
    kind, and recurse on both sides, first the top (or left) part. A region with no such band is a leaf.
    Leaves come out in reading order. Returns (top, left, bottom, right) boxes."""
    if img.size == 0 or img.sum() <= thresh:
        return []
    rows = np.nonzero(img.sum(1) > thresh)[0]
    cols = np.nonzero(img.sum(0) > thresh)[0]
    img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    top, left = top + int(rows[0]), left + int(cols[0])
    best = None
    for axis, min_gap in ((0, min_row_gap), (1, min_col_gap)):
        ink = img.sum(1 - axis) > thresh
        start = None
        for i, v in enumerate(ink):
            if not v and start is None:
                start = i
            if v and start is not None:
                if i - start >= min_gap and (best is None or i - start > best[0]):
                    best = (i - start, axis, (start + i) // 2)
                start = None
    if best is None:
        return [(top, left, top + img.shape[0], left + img.shape[1])]
    _, axis, cut = best
    if axis == 0:
        return (xy_cut(img[:cut], top, left, min_row_gap, min_col_gap, thresh) +
                xy_cut(img[cut:], top + cut, left, min_row_gap, min_col_gap, thresh))
    return (xy_cut(img[:, :cut], top, left, min_row_gap, min_col_gap, thresh) +
            xy_cut(img[:, cut:], top, left + cut, min_row_gap, min_col_gap, thresh))


def reading_order_accuracy(pred_boxes, true_tops_lefts) -> float:
    """Fraction of positions where the predicted line is the true line at that position. A predicted box is
    matched to the true line whose top-left corner lies inside it."""
    def match(box):
        t, l, b, r = box
        for k, (tt, ll) in enumerate(true_tops_lefts):
            if t - 3 <= tt + 2 <= b and l - 3 <= ll + 2 <= r:
                return k
        return -1
    got = [match(b) for b in pred_boxes]
    return float(np.mean([g == k for k, g in enumerate(got)])) if got else 0.0


def lines_in_block(page: np.ndarray, box, thresh: float = 0.05):
    """Split a block into text lines by blank rows; returns line boxes top to bottom."""
    t, l, b, r = box
    region = page[t:b, l:r]
    ink = region.sum(1) > thresh
    out, start = [], None
    for i, v in enumerate(list(ink) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((t + start, l, t + i, r))
            start = None
    return out


# ---------------------------------------------------------------- key-value extraction
def extract_fields(tokens: list[dict], keys: dict[str, str]) -> dict[str, str | None]:
    """tokens: {"text", "x", "y"} with x, y the token's left and top. For each field, find the token matching
    the key's regex and take the nearest token to its right on (nearly) the same line."""
    out = {}
    for field, pattern in keys.items():
        key = next((t for t in tokens if re.fullmatch(pattern, t["text"], flags=re.I)), None)
        if key is None:
            out[field] = None
            continue
        right = [t for t in tokens if abs(t["y"] - key["y"]) <= 4 and t["x"] > key["x"]]
        out[field] = min(right, key=lambda t: t["x"])["text"] if right else None
    return out


def ocr_page(page: np.ndarray, model: CRNN) -> list[tuple[tuple[int, int, int, int], str]]:
    """Layout analysis (XY-cut) then line recognition (CRNN) for every line, in reading order."""
    out = []
    for box in xy_cut(page):
        t, l, b, r = box
        crop = page[max(t - 2, 0):max(t - 2, 0) + 12, max(l - 2, 0):r + 2]
        crop = np.pad(crop, ((0, 12 - crop.shape[0]), (0, 0)))
        text = "".join(map(str, crnn_predict(model, [(crop, [])])[0]))
        out.append((box, text))
    return out
