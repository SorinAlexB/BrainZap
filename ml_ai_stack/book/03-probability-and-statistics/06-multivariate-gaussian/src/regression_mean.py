"""Regression to the mean as skill + luck (chapter 3.6 extension)."""
from __future__ import annotations

import numpy as np


def skill_luck_seasons(n: int, sd_skill: float, sd_luck: float, mean: float = 0.0, seed: int = 0):
    """Two seasons that share each unit's skill but have independent luck.

    Returns (season1, season2). Each season is mean + skill + luck.
    """
    rng = np.random.default_rng(seed)
    skill = rng.normal(0.0, sd_skill, n)
    s1 = mean + skill + rng.normal(0.0, sd_luck, n)
    s2 = mean + skill + rng.normal(0.0, sd_luck, n)
    return s1, s2


def reliability(sd_skill: float, sd_luck: float) -> float:
    """rho = var(skill) / (var(skill) + var(luck)), the correlation between the two seasons."""
    return sd_skill ** 2 / (sd_skill ** 2 + sd_luck ** 2)


def select_top(s1: np.ndarray, s2: np.ndarray, frac: float = 0.05):
    """Select the top `frac` of units by season 1 and return their (season 1, season 2) values."""
    cut = np.quantile(s1, 1.0 - frac)
    keep = s1 >= cut
    return s1[keep], s2[keep]


def shrinkage_prediction(selected_mean_1: float, population_mean: float, rho: float) -> float:
    """Predicted season-2 mean of a group selected on season 1: mu + rho * (group mean - mu)."""
    return population_mean + rho * (selected_mean_1 - population_mean)
