"""Principal components regression, partial least squares and high-dimensional demos (chapter 6.4, Steps 6-8)."""
from __future__ import annotations

import numpy as np


def _standardize(X: np.ndarray):
    mu, sd = X.mean(0), X.std(0)
    return (X - mu) / sd, mu, sd


def pcr_fit(X, y, M: int) -> dict:
    """Standardize X, project on its first M principal directions, regress y on the M scores.

    The scores are orthogonal, so each coefficient is a simple regression: gamma_m = z_m'y / d_m^2.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    Xs, mu, sd = _standardize(X)
    ybar = y.mean()
    _, d, Vt = np.linalg.svd(Xs, full_matrices=False)
    V = Vt[:M].T
    Z = Xs @ V
    gamma = (Z.T @ (y - ybar)) / d[:M] ** 2
    return dict(mu=mu, sd=sd, ybar=ybar, V=V, gamma=gamma, coef_std=V @ gamma, M=M)


def pcr_predict(model: dict, X) -> np.ndarray:
    Xs = (np.asarray(X, dtype=float) - model["mu"]) / model["sd"]
    return model["ybar"] + Xs @ model["coef_std"]


def pls1_fit(X, y, M: int) -> dict:
    """Partial least squares with one response (the NIPALS recipe).

    For m = 1..M on standardized, deflated X: direction phi = X'y (scaled to unit length), score z = X phi,
    theta = z'y / z'z, loading p = X'z / z'z, then X <- X - z p' (each column loses its part along z).
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    Xs, mu, sd = _standardize(X)
    ybar = y.mean()
    R, yc = Xs.copy(), y - ybar
    phis, loads, thetas = [], [], []
    for _ in range(M):
        phi = R.T @ yc
        phi /= np.linalg.norm(phi)
        z = R @ phi
        theta = (z @ yc) / (z @ z)
        p = R.T @ z / (z @ z)
        R = R - np.outer(z, p)
        phis.append(phi)
        loads.append(p)
        thetas.append(theta)
    return dict(mu=mu, sd=sd, ybar=ybar, phi=np.array(phis), load=np.array(loads), theta=np.array(thetas), M=M)


def pls1_scores(model: dict, X) -> np.ndarray:
    """The M PLS scores of new rows, built by the same project-and-deflate loop."""
    R = (np.asarray(X, dtype=float) - model["mu"]) / model["sd"]
    Z = []
    for phi, p in zip(model["phi"], model["load"]):
        z = R @ phi
        Z.append(z)
        R = R - np.outer(z, p)
    return np.array(Z).T


def pls1_predict(model: dict, X) -> np.ndarray:
    return model["ybar"] + pls1_scores(model, X) @ model["theta"]


def cv_mse_by_m(fit, predict, X, y, ms, k: int = 10, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """k-fold CV: mean over folds of the held-out MSE, and its standard error, for each number of components M."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    idx = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    errs = np.zeros((len(ms), k))
    for f, te in enumerate(folds):
        tr = np.setdiff1d(idx, te)
        for i, M in enumerate(ms):
            mod = fit(X[tr], y[tr], M)
            errs[i, f] = np.mean((y[te] - predict(mod, X[te])) ** 2)
    return errs.mean(1), errs.std(1, ddof=1) / np.sqrt(k)


def one_se_choice(ms, mean, se) -> int:
    """Smallest model whose CV error is within one standard error of the best one."""
    ms = np.asarray(ms)
    best = int(np.argmin(mean))
    return int(ms[np.nonzero(mean <= mean[best] + se[best])[0][0]])


def low_variance_signal_data(n: int = 200, p: int = 10, seed: int = 0, noise: float = 0.5):
    """Features share a loud latent factor (sd 5) that is irrelevant and a quiet one (sd 1) that drives y."""
    load = np.random.default_rng(123)                  # the feature loadings are fixed; seed only draws the rows
    a, b = load.normal(size=p), load.normal(size=p)
    rng = np.random.default_rng(seed)
    loud, quiet = rng.normal(0, 5, n), rng.normal(0, 1, n)
    X = np.outer(loud, a) + np.outer(quiet, b) + 0.3 * rng.normal(size=(n, p))
    y = 2.0 * quiet + noise * rng.normal(size=n)
    return X, y


def low_rank_data(n: int = 200, p: int = 10, rank: int = 3, seed: int = 0, noise: float = 1.0):
    """Features are noisy copies of `rank` latent factors; y depends on the leading factors."""
    A = np.random.default_rng(321).normal(size=(rank, p))   # fixed loadings; seed only draws the rows
    rng = np.random.default_rng(seed)
    T = rng.normal(size=(n, rank)) * np.array([3.0, 2.0, 1.5][:rank])
    X = T @ A + 0.3 * rng.normal(size=(n, p))
    y = T[:, 0] + T[:, 1] + noise * rng.normal(size=n)
    return X, y


def noise_feature_experiment(ps, n: int = 20, n_sims: int = 200, n_test: int = 2000, seed: int = 0) -> dict:
    """y = 1 + 2 x1 + noise (sd 1) with p - 1 extra pure-noise features. Least squares for each p in ps.

    Returns, per p: mean training R^2, mean training MSE, median test MSE and median sigma2-hat = RSS / (n - p - 1)
    (nan when n - p - 1 <= 0).
    """
    rng = np.random.default_rng(seed)
    P = max(ps)
    X_te = rng.normal(size=(n_test, P))
    y_te = 1 + 2 * X_te[:, 0] + rng.normal(size=n_test)
    out = {k: [] for k in ("r2", "train_mse", "test_mse", "sigma2")}
    store = {p: {k: [] for k in out} for p in ps}
    for _ in range(n_sims):
        X = rng.normal(size=(n, P))
        y = 1 + 2 * X[:, 0] + rng.normal(size=n)
        tss = ((y - y.mean()) ** 2).sum()
        for p in ps:
            A = np.column_stack([np.ones(n), X[:, :p]])
            b = np.linalg.lstsq(A, y, rcond=None)[0]
            rss = float(((y - A @ b) ** 2).sum())
            store[p]["r2"].append(1 - rss / tss)
            store[p]["train_mse"].append(rss / n)
            store[p]["test_mse"].append(np.mean((y_te - np.column_stack([np.ones(n_test), X_te[:, :p]]) @ b) ** 2))
            store[p]["sigma2"].append(rss / (n - p - 1) if n - p - 1 > 0 else np.nan)
    return dict(ps=list(ps), r2=[np.mean(store[p]["r2"]) for p in ps],
                train_mse=[np.mean(store[p]["train_mse"]) for p in ps],
                test_mse=[np.median(store[p]["test_mse"]) for p in ps],
                sigma2=[np.nanmedian(store[p]["sigma2"]) if n - p - 1 > 0 else np.nan for p in ps])


def criteria_choice(n: int = 20, P: int = 18, n_sims: int = 400, seed: int = 0) -> dict:
    """Pick the size p of nested models (first p features, true size 1) with three criteria; return the picks.

    adj_r2: maximize adjusted R^2. cp: minimize (RSS + 2 (p + 1) s2) / n, with s2 = RSS_full / (n - P - 1).
    bic: minimize (RSS + log(n) (p + 1) s2) / n. Also returns the sigma2-hat of the full model for each simulation.
    """
    rng = np.random.default_rng(seed)
    ps = np.arange(1, P + 1)
    picks = {"adj_r2": [], "cp": [], "bic": []}
    s2_full = []
    for _ in range(n_sims):
        X = rng.normal(size=(n, P))
        y = 1 + 2 * X[:, 0] + rng.normal(size=n)
        tss = ((y - y.mean()) ** 2).sum()
        rss = []
        for p in ps:
            A = np.column_stack([np.ones(n), X[:, :p]])
            b = np.linalg.lstsq(A, y, rcond=None)[0]
            rss.append(((y - A @ b) ** 2).sum())
        rss = np.array(rss)
        df = n - ps - 1
        s2 = rss[-1] / df[-1]
        s2_full.append(s2)
        picks["adj_r2"].append(ps[np.argmax(1 - (rss / df) / (tss / (n - 1)))])
        picks["cp"].append(ps[np.argmin((rss + 2 * (ps + 1) * s2) / n)])
        picks["bic"].append(ps[np.argmin((rss + np.log(n) * (ps + 1) * s2) / n)])
    return dict(picks={k: np.array(v) for k, v in picks.items()}, sigma2_full=np.array(s2_full))


def lasso_noise_features_mse(p: int, n: int = 100, n_real: int = 20, n_sims: int = 5, seed: int = 0) -> tuple:
    """5-fold-CV lasso when only n_real of p features matter (noise sd 1, features N(0, 1)).

    Returns (mean test MSE, mean number of noise features selected, mean share of the real weights' total
    magnitude that the fit keeps), averaged over n_sims data sets.
    """
    from sklearn.linear_model import LassoCV

    mses, n_noise, kept = [], [], []
    for s in range(n_sims):
        rng = np.random.default_rng(seed + s)
        w = np.zeros(p)
        w[:n_real] = rng.choice([-1.0, 1.0], n_real) * rng.uniform(0.3, 1.0, n_real)
        X = rng.normal(size=(n, p))
        y = X @ w + rng.normal(size=n)
        X_te = rng.normal(size=(2000, p))
        y_te = X_te @ w + rng.normal(size=2000)
        m = LassoCV(cv=5, random_state=0).fit(X, y)
        mses.append(np.mean((y_te - m.predict(X_te)) ** 2))
        n_noise.append(np.count_nonzero(m.coef_[n_real:]))
        kept.append(np.abs(m.coef_[:n_real]).sum() / np.abs(w[:n_real]).sum())
    return float(np.mean(mses)), float(np.mean(n_noise)), float(np.mean(kept))
