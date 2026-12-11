import numpy as np
import pytest

from item2vec_playlists import (chance_purity, genre_purity, hit_at_k, make_playlists, next_song_scores_embedding,
                                next_song_scores_knn, song_index)
from skipgram_glove import Vocab, train_sgns


@pytest.fixture(scope="module")
def trained():
    pl, genre, hit = make_playlists(n_playlists=1200, seed=1)
    test, train = pl[:150], pl[150:]
    vocab = Vocab(train)
    V, U, _ = train_sgns(vocab.encode(train), len(vocab), vocab.counts, dim=24, window=20, k=10,
                         epochs=3, lr=0.2, t=None, seed=0, batch=256)
    order = np.array([song_index(w) for w in vocab.words])
    E = np.zeros((500, 24))
    E[order] = V + U
    M = np.zeros((len(train), 500))
    for i, p in enumerate(train):
        M[i, [song_index(w) for w in p]] = 1
    tests = [[song_index(w) for w in p] for p in test]
    return E, M, tests, genre, hit


def test_playlists_have_no_repeats_and_right_size():
    pl, genre, hit = make_playlists(n_playlists=200)
    assert len(pl) == 200 and all(len(set(p)) == len(p) and 12 <= len(p) <= 20 for p in pl)
    assert len(genre) == 500 and hit.sum() == 16
    assert make_playlists(n_playlists=50)[0] == make_playlists(n_playlists=50)[0]


def test_genre_purity_beats_twice_chance(trained):
    E, M, tests, genre, hit = trained
    seeds = np.flatnonzero(~hit)[::5]
    assert genre_purity(E, genre, seeds) > 2 * chance_purity(genre, seeds)


def test_embedding_next_song_beats_popularity(trained):
    E, M, tests, genre, hit = trained
    pop = M.sum(0)
    emb = hit_at_k(lambda c: next_song_scores_embedding(E, c), tests)
    assert emb > hit_at_k(lambda c: pop, tests) + 0.05


def test_hit_at_k_oracle_and_excludes_context():
    tests = [[0, 1, 2, 3], [4, 5, 6, 7]]
    oracle = lambda c: np.eye(10)[3] if c[0] == 0 else np.eye(10)[7]
    assert hit_at_k(oracle, tests, k=1) == 1.0
    # the highest score sits on a context song, which must be skipped; the next one is the target
    favour = lambda c: np.where(np.arange(10) == c[0], 5.0, np.where(np.arange(10) == c[-1] + 1, 4.0, 0.0))
    assert hit_at_k(favour, tests, k=1) == 1.0


def test_knn_scores_shape(trained):
    E, M, tests, genre, hit = trained
    assert next_song_scores_knn(M, [1, 2]).shape == (500,)
