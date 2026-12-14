import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance

from credit_monitoring import segment_psi, stability_table


def frames(seed=0):
    rng = np.random.default_rng(seed)

    def make(n):
        return pd.DataFrame({"income": rng.lognormal(10.5, 0.5, n), "age": rng.normal(45, 12, n),
                             "segment": rng.choice(["new", "old"], n, p=[0.2, 0.8])})
    ref, new = make(20000), make(5000)
    new["income"] = new["income"] * np.where(new["segment"] == "new", 1.5, 1.0)
    new["age"] = new["age"] + 8
    return ref, new


def test_stability_table_shape_and_wasserstein_in_feature_units():
    ref, new = frames()
    t = stability_table(ref[["income", "age"]], new[["income", "age"]])
    assert list(t.index) == ["income", "age"] and {"psi", "ks", "wasserstein"} <= set(t.columns)
    assert t.loc["age", "wasserstein"] == pytest.approx(8.0, abs=0.7)           # the shift of 8 years
    assert t.loc["age", "wasserstein"] == pytest.approx(wasserstein_distance(ref["age"], new["age"]))


def test_segment_psi_finds_the_moved_segment_that_the_total_hides():
    ref, new = frames()
    total = stability_table(ref[["income"]], new[["income"]]).loc["income", "psi"]
    seg = segment_psi(ref, new, "income", "segment")
    assert total < 0.1 and seg["new"] > 0.25 and seg["old"] < 0.05
    assert set(seg) == {"new", "old"}
