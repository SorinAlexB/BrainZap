import itertools
import random

import numpy as np
import pytest
from scipy.integrate import quad

from expert_fuzzy_solutions import (associativity_gap, fan_firing, fan_system,
                                    mamdani_vs_sugeno_gap, needed_evidence,
                                    rule_contribution, sugeno_fan)
from expert_rules import THRESHOLD, combine_cf, explain, infer, parse_rules
from fuzzy_mamdani import (centroid, f_and, f_not, f_or, gaussian,
                           sugeno_infer, trapezoidal, triangular)

RULES = parse_rules([
    "R1: lights_dim & slow_crank => weak_battery (0.8)",
    "R2: clicking_noise & no_crank => weak_battery (0.7)",
    "R3: cold_weather => weak_battery (0.3)",
    "R4: radio_works => weak_battery (-0.5)",
    "R5: weak_battery & battery_old => replace_battery (0.9)",
    "R6: weak_battery => try_jump_start (0.8)",
    "R7: cranks_normally & fuel_gauge_empty => out_of_fuel (0.9)",
])
EVIDENCE = {"lights_dim": 1.0, "slow_crank": 0.9, "clicking_noise": 0.8, "no_crank": 0.6,
            "cold_weather": 1.0, "radio_works": 0.7, "battery_old": 0.8}


# ---- certainty factors ----

def test_combine_known_values():
    assert combine_cf(0.6, 0.6) == pytest.approx(0.84)
    assert combine_cf(-0.4, -0.4) == pytest.approx(-0.64)
    assert combine_cf(0.8, -0.5) == pytest.approx(0.6)
    assert combine_cf(0.8, -0.8) == 0.0
    assert combine_cf(1.0, -1.0) == 0.0
    assert combine_cf(0.0, 0.7) == 0.7


def test_combine_is_noisy_or_for_positives():
    rng = random.Random(0)
    for _ in range(100):
        x, y = rng.random(), rng.random()
        assert combine_cf(x, y) == pytest.approx(1 - (1 - x) * (1 - y))


def test_combine_commutative_associative_and_bounded():
    assert associativity_gap() < 1e-9
    rng = random.Random(1)
    for _ in range(500):
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        assert combine_cf(x, y) == pytest.approx(combine_cf(y, x))
        assert -1 <= combine_cf(x, y) <= 1


def test_infer_values():
    b = infer(RULES, EVIDENCE)
    assert b["weak_battery"] == pytest.approx(0.8251, abs=1e-4)
    assert b["replace_battery"] == pytest.approx(0.72)
    assert b["try_jump_start"] == pytest.approx(0.8 * b["weak_battery"])
    assert "out_of_fuel" not in b


def test_infer_matches_manual_combination():
    contributions = [0.8 * 0.9, 0.7 * 0.6, 0.3 * 1.0, -0.5 * 0.7]
    total = 0.0
    for c in contributions:
        total = combine_cf(total, c)
    assert infer(RULES, EVIDENCE)["weak_battery"] == pytest.approx(total)


def test_threshold_blocks_weak_premises():
    b = infer(RULES, {**EVIDENCE, "lights_dim": THRESHOLD})
    # R1 premise = min(0.2, 0.9) = 0.2, not above the threshold
    manual = 0.0
    for c in [0.7 * 0.6, 0.3, -0.35]:
        manual = combine_cf(manual, c)
    assert b["weak_battery"] == pytest.approx(manual)


def test_no_evidence_no_conclusions():
    assert infer(RULES, {}) == {}


def test_negative_evidence_only_lowers_belief():
    b = infer(RULES, {"radio_works": 1.0})
    assert b["weak_battery"] == pytest.approx(-0.5)
    assert "replace_battery" not in b


def test_cycle_detected_or_stable():
    rules = parse_rules(["A1: p => q (0.5)", "A2: q => p (0.5)"])
    assert infer(rules, {"p": 1.0})["q"] == pytest.approx(0.5)


def test_explain_mentions_rules():
    text = "\n".join(explain(RULES, infer(RULES, EVIDENCE), "replace_battery"))
    assert "R5" in text and "R1" in text and "R4" in text


def test_exercise_contribution():
    assert rule_contribution(0.8, [0.9, 0.6]) == pytest.approx(0.48)
    assert combine_cf(0.5, 0.4) == pytest.approx(0.7)
    assert combine_cf(0.5, -0.2) == pytest.approx(0.375)


def test_exercise_needed_evidence():
    assert needed_evidence(RULES, "replace_battery") == {
        "lights_dim", "slow_crank", "clicking_noise", "no_crank", "cold_weather",
        "radio_works", "battery_old"}
    assert needed_evidence(RULES, "out_of_fuel") == {"cranks_normally", "fuel_gauge_empty"}
    assert needed_evidence(RULES, "unknown") == set()


# ---- fuzzy sets ----

def test_membership_shapes():
    tri = triangular(0, 5, 10)
    assert tri([0, 2.5, 5, 7.5, 10, -1, 11]).tolist() == [0, 0.5, 1, 0.5, 0, 0, 0]
    trap = trapezoidal(0, 2, 4, 8)
    assert trap([0, 1, 2, 3, 4, 6, 8]).tolist() == [0, 0.5, 1, 1, 1, 0.5, 0]
    left = triangular(0, 0, 10)                       # left shoulder
    assert left([0, 5, 10]).tolist() == [1, 0.5, 0]
    right = trapezoidal(10, 20, 30, 30)               # right shoulder
    assert right([5, 15, 25, 30, 35]).tolist() == [0, 0.5, 1, 1, 0]
    g = gaussian(0, 1)
    assert g(0) == 1 and g(1) == pytest.approx(np.exp(-0.5))


def test_membership_in_unit_interval():
    x = np.linspace(-5, 50, 500)
    for mu in (triangular(0, 10, 20), trapezoidal(5, 10, 20, 30), gaussian(10, 4)):
        v = mu(x)
        assert v.min() >= 0 and v.max() <= 1


def test_zadeh_operators_reduce_to_boolean():
    for a, b in itertools.product([0.0, 1.0], repeat=2):
        assert bool(f_and(a, b)) == (bool(a) and bool(b))
        assert bool(f_or(a, b)) == (bool(a) or bool(b))
        assert bool(f_not(a)) == (not bool(a))
    mu = 0.6
    assert f_or(mu, f_not(mu)) == 0.6
    assert f_and(mu, f_not(mu)) == pytest.approx(0.4)


def test_centroid_of_triangle_closed_form():
    x = np.linspace(0, 40, 4001)
    for a, b, c in [(5, 12, 30), (0, 0, 10), (10, 30, 30)]:
        assert centroid(x, triangular(a, b, c)(x)) == pytest.approx((a + b + c) / 3, abs=1e-2)


def test_centroid_empty_set_raises():
    with pytest.raises(ValueError):
        centroid(np.linspace(0, 1, 11), np.zeros(11))


def test_mamdani_hand_calculation():
    fan = fan_system()
    case = {"temp": 24, "hum": 60}
    assert fan.fuzzify(case)["temp"] == pytest.approx({"cool": 0.0, "warm": 0.6, "hot": 0.4})
    assert fan.firing_strengths(case) == pytest.approx([0.0, 0.0, 0.6, 0.4])
    # reference: adaptive integration of the aggregated set
    def mu(y):
        return max(min(s, float(r_mu(y))) for s, r_mu in
                   zip(fan.firing_strengths(case), [fan.output_terms[r.consequent] for r in fan.rules]))
    num = quad(lambda y: y * mu(y), 0, 100, points=[25, 50, 75], limit=200)[0]
    den = quad(mu, 0, 100, points=[25, 50, 75], limit=200)[0]
    assert fan.infer(case) == pytest.approx(num / den, abs=1e-3)


def test_single_rule_output_is_clipped_consequent_centroid():
    fan = fan_system()
    # temp 0: only "cool" fires fully -> centroid of the slow triangle (0, 0, 50) = 50/3
    assert fan.infer({"temp": 0, "hum": 50}) == pytest.approx(50 / 3, abs=1e-2)
    # fast at full strength: centroid of triangle (50, 100, 100) = 250/3
    assert fan.infer({"temp": 40, "hum": 50}) == pytest.approx(250 / 3, abs=1e-2)


def test_mamdani_output_continuous():
    fan = fan_system()
    ys = [fan.infer({"temp": t, "hum": 60}) for t in np.arange(0, 40.01, 0.1)]
    assert np.abs(np.diff(ys)).max() < 2.0


def test_exercise_fan_firing():
    assert fan_firing(17, 40) == pytest.approx([0.3, 0.5, 0.5, 0.0])


def test_sugeno():
    assert sugeno_infer([0.6, 0.4], [80, 80]) == pytest.approx(80)
    assert sugeno_infer([1.0, 1.0], [0, 100]) == pytest.approx(50)
    with pytest.raises(ValueError):
        sugeno_infer([0, 0], [1, 2])
    assert sugeno_fan(24, 60) == pytest.approx(83.0)
    assert 0 <= mamdani_vs_sugeno_gap() < 20
