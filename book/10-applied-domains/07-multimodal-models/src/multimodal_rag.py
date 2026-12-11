"""Multimodal retrieval for chapter 10.7: a gallery of 'images' (feature vectors) with imperfect captions, searched by a
two-tower model (text query -> image features) and by BM25 over the captions, and the two combined."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch

from multimodal_fusion import TwoTower, train_two_tower

OBJECTS = ["boat", "bridge", "tram", "bike", "tower", "market", "harbour", "bench"]
COLOURS = ["red", "blue", "green", "yellow", "grey"]
VOCAB = OBJECTS + COLOURS


def _tables(d_img: int = 32, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((len(OBJECTS), d_img)), rng.standard_normal((len(COLOURS), d_img))


def make_gallery(n: int, seed: int, noise: float = 0.8, colour_in_caption: float = 0.5, generic_caption: float = 0.15):
    """n pictures with an object and a colour. The 'image' is the sum of the object's and the colour's fixed vectors plus
    noise. The caption names the object, names the colour only with probability `colour_in_caption`, and with probability
    `generic_caption` says nothing useful at all: captions are the lossy summaries real galleries come with."""
    rng = np.random.default_rng(seed)
    eo, ec = _tables()
    obj = rng.integers(len(OBJECTS), size=n)
    col = rng.integers(len(COLOURS), size=n)
    img = eo[obj] + ec[col] + noise * rng.standard_normal((n, eo.shape[1]))
    captions = []
    for o, c in zip(obj, col):
        r = rng.random()
        if r < generic_caption:
            captions.append("a photo from the trip")
        elif r < generic_caption + (1 - generic_caption) * colour_in_caption:
            captions.append(f"a {COLOURS[c]} {OBJECTS[o]} by the water")
        else:
            captions.append(f"a {OBJECTS[o]} by the water")
    return torch.tensor(img, dtype=torch.float32), captions, obj, col


def text_features(object_idx: np.ndarray, colour_idx: np.ndarray) -> torch.Tensor:
    """Multi-hot over the 13-word vocabulary: the query 'red boat' lights up 'boat' and 'red'."""
    x = np.zeros((len(object_idx), len(VOCAB)))
    x[np.arange(len(object_idx)), object_idx] = 1
    x[np.arange(len(object_idx)), len(OBJECTS) + colour_idx] = 1
    return torch.tensor(x, dtype=torch.float32)


def train_retriever(n_train: int = 2000, steps: int = 300, seed: int = 0) -> TwoTower:
    torch.manual_seed(seed)
    img, _, obj, col = make_gallery(n_train, seed=100)
    model = TwoTower(d_img=img.shape[1], d_txt=len(VOCAB))
    train_two_tower(model, img, text_features(obj, col), steps=steps, batch=64)
    return model


class CaptionBM25:
    def __init__(self, captions: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs = [c.lower().split() for c in captions]
        self.tf = [Counter(d) for d in self.docs]
        self.len = np.array([len(d) for d in self.docs], dtype=float)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - m + 0.5) / (m + 0.5)) for w, m in df.items()}
        self.k1, self.b, self.avg = k1, b, self.len.mean()

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for w in set(query.lower().split()):
            if w in self.idf:
                f = np.array([tf.get(w, 0) for tf in self.tf], dtype=float)
                out += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return out


def rank_by_two_tower(model: TwoTower, image_emb: torch.Tensor, o: int, c: int) -> np.ndarray:
    with torch.no_grad():
        q = model.text(text_features(np.array([o]), np.array([c])))
        sim = torch.nn.functional.normalize(image_emb, dim=-1) @ torch.nn.functional.normalize(q, dim=-1).T
    return np.argsort(-sim[:, 0].numpy(), kind="stable")


def rank_by_captions(bm: CaptionBM25, o: int, c: int) -> np.ndarray:
    return np.argsort(-bm.scores(f"{COLOURS[c]} {OBJECTS[o]}"), kind="stable")


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    score: dict[int, float] = {}
    for r in rankings:
        for pos, i in enumerate(r):
            score[int(i)] = score.get(int(i), 0.0) + 1.0 / (k + pos + 1)
    return np.array(sorted(score, key=lambda i: (-score[i], i)))


def precision_and_recall(ranking: np.ndarray, obj: np.ndarray, col: np.ndarray, o: int, c: int, k: int = 10, depth: int = 30) -> tuple[float, float]:
    """Precision at k and recall within `depth`, where a picture matches only if object and colour both do."""
    match = (obj == o) & (col == c)
    return float(match[ranking[:k]].mean()), float(match[ranking[:depth]].sum() / max(match.sum(), 1))


def grounded_answer(ranking: np.ndarray, captions: list[str], obj: np.ndarray, col: np.ndarray, o: int, c: int, k: int = 3) -> tuple[str, bool]:
    """A stand-in generator: it answers with the captions of the top k pictures. The answer counts as grounded when every
    quoted picture really shows the requested object and colour (the check uses the hidden labels)."""
    top = ranking[:k]
    return "; ".join(captions[i] for i in top), bool(((obj[top] == o) & (col[top] == c)).all())
