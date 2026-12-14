import numpy as np

from series_forecasting import fit_ar, make_series, make_windows, r2, train_rnn


def split(seed=0):
    X, dow = make_series(seed=seed)
    W, y, prev, d = make_windows(X, dow)
    cut = int(0.75 * len(y))
    return W, y, prev, d, slice(0, cut), slice(cut, len(y))


def test_window_shapes_and_alignment():
    X, dow = make_series(n_days=50)
    W, y, prev, d = make_windows(X, dow, L=5)
    assert W.shape == (45, 5, 3)
    assert np.array_equal(y, X[5:, 0]) and np.array_equal(prev, X[4:-1, 0])
    assert np.array_equal(W[0], X[:5]) and np.array_equal(d, dow[5:])


def test_models_beat_naive_and_rnn_close_to_ar():
    W, y, prev, d, tr, te = split(0)
    naive = r2(y[te], prev[te])
    ar = r2(y[te], fit_ar(W[tr], y[tr])(W[te]))
    rnn = r2(y[te], train_rnn(W[tr], y[tr], seed=0)(W[te]))
    assert ar > naive and rnn > naive
    assert rnn >= ar - 0.05


def test_day_of_week_raises_ar_r2():
    W, y, prev, d, tr, te = split(0)
    plain = r2(y[te], fit_ar(W[tr], y[tr])(W[te]))
    with_day = r2(y[te], fit_ar(W[tr], y[tr], d[tr])(W[te], d[te]))
    assert with_day > plain + 0.03
