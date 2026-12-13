"""Per-characteristic and per-segment stability tables (chapter 14.8, step 12).

stability_table   PSI (the characteristic stability index), KS statistic and Wasserstein distance per column
segment_psi       PSI of one column inside each segment of a categorical column
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from drift_monitor import ks_statistic, psi


def stability_table(ref: pd.DataFrame, new: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """One row per numeric column. In credit scoring the PSI of one input characteristic is called its
    characteristic stability index (CSI); the same formula applied to the score itself is the PSI of the score.
    Wasserstein distance is in the units of the column: the average distance mass must move to turn one sample into the other.
    """
    rows = []
    for col in ref.columns:
        a, b = ref[col].to_numpy(float), new[col].to_numpy(float)
        rows.append({"characteristic": col, "psi": psi(a, b, bins), "ks": ks_statistic(a, b),
                     "wasserstein": float(wasserstein_distance(a, b)), "ref_std": float(a.std())})
    return pd.DataFrame(rows).set_index("characteristic")


def segment_psi(ref: pd.DataFrame, new: pd.DataFrame, column: str, segment_column: str, bins: int = 10) -> dict[str, float]:
    """PSI of `column` computed separately for each value of `segment_column` (present in both frames)."""
    out = {}
    for seg in sorted(set(ref[segment_column]) & set(new[segment_column])):
        out[str(seg)] = psi(ref.loc[ref[segment_column] == seg, column].to_numpy(float),
                            new.loc[new[segment_column] == seg, column].to_numpy(float), bins)
    return out
