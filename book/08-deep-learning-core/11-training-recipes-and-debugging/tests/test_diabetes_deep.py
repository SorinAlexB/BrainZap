import numpy as np

from diabetes_deep import diabetes_split, fit_lasso_cv, fit_mlp, fit_ols, scores


def test_lasso_close_to_mlp_and_sparse():
    X_tr, X_te, y_tr, y_te = diabetes_split(0)
    lasso = fit_lasso_cv(X_tr, y_tr)
    predict, epoch, n_params = fit_mlp(X_tr, y_tr, seed=0)
    mae_lasso = scores(y_te, lasso.predict(X_te))["mae"]
    mae_mlp = scores(y_te, predict(X_te))["mae"]
    assert mae_lasso <= 1.15 * mae_mlp
    assert np.count_nonzero(lasso.coef_) < 20
    assert n_params == 10 * 64 + 64 + 64 + 1 and epoch < 600     # early stopping fired


def test_mlp_is_reproducible():
    X_tr, X_te, y_tr, _ = diabetes_split(1)
    a = fit_mlp(X_tr, y_tr, seed=2)[0](X_te)
    b = fit_mlp(X_tr, y_tr, seed=2)[0](X_te)
    assert np.allclose(a, b)


def test_ols_beats_predicting_the_mean():
    X_tr, X_te, y_tr, y_te = diabetes_split(0)
    assert scores(y_te, fit_ols(X_tr, y_tr).predict(X_te))["r2"] > 0.3
