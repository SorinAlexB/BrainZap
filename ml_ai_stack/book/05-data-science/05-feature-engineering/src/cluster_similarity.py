"""Chapter 5.5: a custom scikit-learn transformer that follows the estimator contract.

`ClusterSimilarity` replaces coordinates by the similarity of each point to learned cluster centres.
`CenterShift` is the smallest legal transformer; the tests run scikit-learn's own checker on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils.validation import check_is_fitted, validate_data


class CenterShift(TransformerMixin, BaseEstimator):
    """Subtract the column means learned in fit. The smallest transformer that follows the contract."""

    def fit(self, X, y=None):
        X = validate_data(self, X)                      # also records n_features_in_
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return X - self.mean_

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray([f"{n}_centered" for n in self._names(input_features)], dtype=object)

    def _names(self, input_features):
        return list(input_features) if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)]


class ClusterSimilarity(TransformerMixin, BaseEstimator):
    """RBF similarity of each row to the centres of a k-means clustering learned in fit.

    __init__ only stores its arguments; fit learns `kmeans_` (note the trailing underscore).
    """

    def __init__(self, n_clusters: int = 10, gamma: float = 1.0, random_state: int | None = None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None):
        X = validate_data(self, X)                      # checks the input and records n_features_in_
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(X)
        return self

    def transform(self, X):
        check_is_fitted(self, "kmeans_")
        X = validate_data(self, X, reset=False)
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        check_is_fitted(self, "kmeans_")
        return np.asarray([f"cluster_{i}_similarity" for i in range(self.n_clusters)], dtype=object)


def make_geo_rents(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Listings with (lat, lon)-like coordinates and a rent with three hot spots.

    log(rent) = 6 + 0.8 log(area) + sum of three Gaussian bumps in space + noise. Coordinates lie in [0, 10]^2.
    """
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 10, size=(n, 2))
    area = np.exp(rng.normal(4.1, 0.3, n))
    hot = np.array([[2.0, 2.5], [7.5, 3.0], [5.0, 8.0]])
    bump = rbf_kernel(xy, hot, gamma=1 / (2 * 1.2**2)) @ np.array([0.5, 0.35, 0.6])
    log_rent = 3.0 + 0.8 * np.log(area) + bump + rng.normal(0, 0.05, n)
    return pd.DataFrame({"lat": xy[:, 0], "lon": xy[:, 1], "area": area, "rent": np.round(np.exp(log_rent))})
