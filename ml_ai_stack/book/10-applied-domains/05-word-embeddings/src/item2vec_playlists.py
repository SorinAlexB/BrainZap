"""item2vec (chapter 10.5, Step 8): treat playlists as sentences and songs as words.

Synthetic playlists come from latent genres, so we know which neighbours are right.
"""
from __future__ import annotations

import numpy as np


def make_playlists(n_songs: int = 500, n_genres: int = 8, n_playlists: int = 3000, n_hits: int = 16,
                   seed: int = 0) -> tuple[list[list[str]], np.ndarray, np.ndarray]:
    """Return (playlists of song names, genre of each song, is-hit flag of each song).

    Songs are split evenly into genres; within a genre popularity falls off like 1/rank.
    The first `n_hits` songs of the catalogue are cross-genre hits: they are drawn into any
    playlist with a fixed probability and have the genre of the block they sit in.
    A playlist draws from one main genre and, half of the time, a second one.
    """
    rng = np.random.default_rng(seed)
    genre = np.repeat(np.arange(n_genres), int(np.ceil(n_songs / n_genres)))[:n_songs]
    is_hit = np.zeros(n_songs, bool)
    is_hit[rng.choice(n_songs, n_hits, replace=False)] = True
    weight = np.zeros(n_songs)
    for g in range(n_genres):
        members = np.flatnonzero((genre == g) & ~is_hit)
        weight[members] = 1.0 / np.arange(1, len(members) + 1)
        weight[members] /= weight[members].sum()
    hits = np.flatnonzero(is_hit)
    playlists = []
    for _ in range(n_playlists):
        g1 = int(rng.integers(n_genres))
        g2 = int(rng.integers(n_genres)) if rng.random() < 0.5 else g1
        length = int(rng.integers(12, 21))
        songs: list[int] = []
        while len(songs) < length:
            if rng.random() < 0.08:
                s = int(rng.choice(hits))
            else:
                g = g1 if rng.random() < 0.75 else g2
                s = int(rng.choice(n_songs, p=_genre_p(weight, genre, g)))
            if s not in songs:
                songs.append(s)
        playlists.append([f"song{s:03d}" for s in songs])
    return playlists, genre, is_hit


def _genre_p(weight: np.ndarray, genre: np.ndarray, g: int) -> np.ndarray:
    p = np.where(genre == g, weight, 0.0)
    return p / p.sum()


def song_index(name: str) -> int:
    return int(name[4:])


def genre_purity(E: np.ndarray, genre: np.ndarray, seeds: np.ndarray, k: int = 10) -> float:
    """Mean share of the k cosine-nearest songs that share the seed song's genre."""
    En = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)
    sims = En[seeds] @ En.T
    sims[np.arange(len(seeds)), seeds] = -np.inf
    top = np.argsort(-sims, axis=1)[:, :k]
    return float((genre[top] == genre[seeds][:, None]).mean())


def chance_purity(genre: np.ndarray, seeds: np.ndarray) -> float:
    """Expected purity of k random songs: the share of the catalogue in the seed's genre."""
    share = np.bincount(genre) / len(genre)
    return float(share[genre[seeds]].mean())


def next_song_scores_embedding(E: np.ndarray, context: list[int]) -> np.ndarray:
    """Score every song by cosine to the mean of the context songs' normalised vectors."""
    En = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)
    centre = En[context].mean(axis=0)
    return En @ centre


def next_song_scores_knn(train_matrix: np.ndarray, context: list[int]) -> np.ndarray:
    """Item-based nearest-neighbour score: sum of cosine similarities (over playlists) to the context songs."""
    norms = np.linalg.norm(train_matrix, axis=0).clip(1e-12)
    sim = (train_matrix.T @ train_matrix) / np.outer(norms, norms)
    np.fill_diagonal(sim, 0.0)
    return sim[:, context].sum(axis=1)


def hit_at_k(scores_fn, tests: list[list[int]], k: int = 10) -> float:
    """Leave-last-out: hide each playlist's last song, rank unseen songs, hit if the hidden one is in the top k."""
    hits = 0
    for pl in tests:
        context, target = pl[:-1], pl[-1]
        s = np.asarray(scores_fn(context), dtype=float).copy()
        s[context] = -np.inf
        hits += int(target in np.argsort(-s)[:k])
    return hits / len(tests)
