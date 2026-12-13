import numpy as np
import torch

from multistep_forecasting import (forecast_all, make_direct_data, make_seq2seq_data, mae_per_horizon,
                                   recursive_forecast, sarima_forecasts)
from series_forecasting import make_series


def test_seq2seq_target_shape_and_alignment():
    X = np.stack([np.arange(40.0), np.arange(40.0) * 10], axis=1)
    inputs, targets, starts = make_seq2seq_data(X, T=6, H=4)
    assert inputs.shape == (len(starts), 6, 2) and targets.shape == (len(starts), 6, 4)
    assert len(starts) == 40 - 6 - 4 + 1
    for n in (0, 5, len(starts) - 1):
        for t in range(6):
            for h in range(4):
                assert targets[n, t, h] == X[starts[n] + t + 1 + h, 0]       # h + 1 steps after position t
    assert targets[-1, -1, -1] == X[-1, 0]                                    # the last window ends at the last day


def test_direct_data_alignment():
    X = np.stack([np.arange(30.0), -np.arange(30.0)], axis=1)
    W, Y = make_direct_data(X, L=5, H=3)
    assert W.shape == (23, 5, 2) and Y.shape == (23, 3)
    assert np.array_equal(Y[4], [9.0, 10.0, 11.0]) and np.array_equal(W[4][:, 0], np.arange(4, 9.0))


def test_recursive_with_horizon_one_equals_the_one_step_model():
    torch.manual_seed(0)
    gru, head = torch.nn.GRU(3, 8, batch_first=True), torch.nn.Linear(8, 3)
    one = lambda w: head(gru(w)[1][0])
    win = torch.randn(5, 14, 3)
    with torch.no_grad():
        assert torch.allclose(recursive_forecast(one, win, 1)[:, 0], one(win)[:, 0])
        two = recursive_forecast(one, win, 2)
        shifted = torch.cat([win[:, 1:], one(win)[:, None, :]], dim=1)       # window after feeding back step 1
        assert torch.allclose(two[:, 1], one(shifted)[:, 0])


def test_forecast_all_shapes_and_beats_seasonal_naive():
    X, _ = make_series(seed=0)
    cut = int(0.75 * len(X))
    origins, truth, preds = forecast_all(X, cut, epochs=15)
    assert truth.shape == (len(origins), 7) and set(preds) == {"recursive", "direct", "seq2seq"}
    assert all(p.shape == truth.shape for p in preds.values())
    assert np.array_equal(truth[0], X[cut:cut + 7, 0])
    seasonal = np.stack([X[origins + 1 + h - 7, 0] for h in range(7)], axis=1)
    for p in preds.values():
        assert mae_per_horizon(truth, p).mean() < mae_per_horizon(truth, seasonal).mean()


def test_sarima_horizon_one_uses_data_up_to_the_origin():
    X, _ = make_series(seed=0)
    cut = int(0.75 * len(X))
    f = sarima_forecasts(X[:, 0], cut, 7)
    assert f.shape == (len(X) - 7 - cut + 1, 7)
    assert mae_per_horizon(np.stack([X[o + 1:o + 8, 0] for o in range(cut - 1, len(X) - 7)]), f)[0] < 1.3
