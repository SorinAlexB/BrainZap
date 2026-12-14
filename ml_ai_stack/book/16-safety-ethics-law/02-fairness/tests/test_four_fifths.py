import pytest

from four_fifths import impact_ratio, max_majority_hires, passes_four_fifths, selection_rate


def test_equal_rates_give_ratio_one_and_pass():
    assert impact_ratio(20, 100, 40, 200) == 1.0 and passes_four_fifths(20, 100, 40, 200)


def test_worked_example_allows_42_majority_hires_out_of_60():
    assert max_majority_hires(60, 200, 100) == 42
    assert passes_four_fifths(18, 100, 42, 200) and not passes_four_fifths(17, 100, 43, 200)
    assert impact_ratio(18, 100, 42, 200) == pytest.approx(0.18 / 0.21)


def test_the_threshold_is_a_ratio_of_rates_not_of_counts():
    # Groups of very different size: the minority is a third of the pool, so equal rates mean one third of the hires.
    assert selection_rate(20, 100) == selection_rate(40, 200)
    assert max_majority_hires(60, 200, 100, threshold=1.0) == 40


def test_stricter_threshold_allows_fewer_majority_hires():
    assert max_majority_hires(60, 200, 100, 0.9) < max_majority_hires(60, 200, 100, 0.8) < max_majority_hires(60, 200, 100, 0.5)


def test_impossible_when_the_minority_cannot_fill_the_rest():
    assert max_majority_hires(10, 5, 2) == -1      # 10 places, only 7 applicants in total


def test_ratio_is_symmetric_in_which_group_is_lower():
    assert impact_ratio(10, 100, 30, 100) == impact_ratio(30, 100, 10, 100) == pytest.approx(1 / 3)
