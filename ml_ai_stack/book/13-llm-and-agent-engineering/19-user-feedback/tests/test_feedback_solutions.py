import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from feedback_solutions import (estimate_leniency, exercise4, exercise5, expected_measured_win_rate, length_advantage,
                                pair_sources, thumbs_selection)
from user_feedback import make_conversations, side_by_side

CONVS = make_conversations(3000)


def test_measured_win_rate_matches_simulation():
    assert expected_measured_win_rate(0.55, 0.08, False) == pytest.approx(0.47)
    assert side_by_side(0.55, 40000, 0.08, randomise=False) == pytest.approx(0.47, abs=0.01)
    assert side_by_side(0.55, 40000, 0.08, randomise=True) == pytest.approx(0.55, abs=0.01)


def test_thumbs_come_from_worse_conversations():
    r = thumbs_selection(CONVS)
    assert r["thumbed_quality"] < r["all_quality"] - 0.05
    assert r["thumb_share"] < 0.08
    assert r["positive_thumb_share"] < r["share_quality_above_half"]


def test_pairs_overrepresent_low_quality():
    r = pair_sources(CONVS)
    assert r["low"] + r["middle"] + r["high"] == pytest.approx(1.0)
    assert r["low"] > 0.25 and r["high"] < 0.3


def test_leniency_estimate_is_close_but_low_because_of_clipping():
    r = exercise4()
    assert r["estimate"] == pytest.approx(r["true"], abs=0.12)
    assert r["estimate"] < r["true"] + 0.05


def test_unbiased_rater_has_zero_leniency():
    r = exercise4(true_leniency=0.0)
    assert abs(r["estimate"]) < 0.15


def test_length_advantage_formula_and_simulation():
    assert length_advantage(1.2, 1.0) == pytest.approx(0.5)
    r = exercise5(1.3)
    assert 0.55 < r["predicted"] < 0.65
    assert length_advantage(2.0, 2.0) > length_advantage(1.0, 2.0)
