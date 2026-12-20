import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from feature_pipelines_solutions import asof_join_tolerance, ewm_spend, leakage_check, psi, training_from_logs


def test_tolerance_and_leakage_check():
    left = pd.DataFrame({"k": [1, 1], "ts": [5.0, 20.0]})
    right = pd.DataFrame({"k": [1], "ts": [4.0], "f": [7]})
    out = asof_join_tolerance(left, right, "k", "ts", tolerance=3.0)
    assert out.f.iloc[0] == 7 and np.isnan(out.f.iloc[1])
    assert leakage_check(pd.DataFrame({"ft": [1, 5], "lt": [2, 4]}), "ft", "lt") == 0.5


def test_ewm_spend():
    ev = pd.DataFrame({"user_id": [1, 1], "ts": [0.0, 7.0], "amount": [8.0, 4.0]})
    v = ewm_spend(ev, pd.DataFrame({"user_id": [1], "ts": [14.0]}))
    assert v.iloc[0] == pytest.approx(8 * 0.25 + 4 * 0.5)


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.02
    assert psi(a, rng.normal(1.0, 1.0, size=5000)) > 0.25


def test_training_from_logs():
    log = pd.DataFrame({"request_id": [1, 2, 3], "x": [0.1, 0.2, 0.3]})
    lab = pd.DataFrame({"request_id": [3, 1], "y": [1, 0]})
    assert training_from_logs(log, lab).request_id.tolist() == [1, 3]
