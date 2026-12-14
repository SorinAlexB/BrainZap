import math

import pytest

from planning import (FakeAssistant, GENERAL_KNOWLEDGE, automation_stage, build_retriever, diagnose_failure, make_items,
                      simulate_acceptance_log, simulate_last_mile, stage_with_interval, steps_to_reach, two_by_two,
                      usefulness_check)


def test_stage_thresholds():
    assert [automation_stage(r) for r in (0.3, 0.6, 0.85, 0.9, 0.99)] == ["crawl", "walk", "walk", "run", "run"]
    assert automation_stage(0.7, walk_at=0.8) == "crawl"


def test_interval_stops_a_premature_promotion():
    small = simulate_acceptance_log(40, 0.9, seed=3)
    by_point, by_bound, (lo, hi) = stage_with_interval(small)
    assert by_point == "run" and by_bound == "walk" and lo < 0.9 < hi
    big = simulate_acceptance_log(20000, 0.95, seed=1)
    assert stage_with_interval(big)[1] == "run"


def test_last_mile_steps_are_monotone_and_match_the_closed_form():
    steps = [steps_to_reach(0.8, t, 0.2) for t in (0.85, 0.9, 0.95, 0.99, 0.999)]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    for t in (0.9, 0.95, 0.99):
        k = steps_to_reach(0.8, t, 0.2)
        assert 0.2 * 0.8 ** k <= 1 - t < 0.2 * 0.8 ** (k - 1)
    assert steps_to_reach(0.9, 0.8, 0.2) == 0
    # the next point of accuracy costs more rounds each time
    assert steps_to_reach(0.95, 0.99, 0.2) > steps_to_reach(0.9, 0.95, 0.2) >= steps_to_reach(0.8, 0.9, 0.2)


def test_last_mile_simulation_tracks_the_closed_form():
    curve = simulate_last_mile(20000, 0.8, 0.2, 8, seed=0)
    for k, acc in enumerate(curve):
        assert acc == pytest.approx(1 - 0.2 * 0.8 ** k, abs=0.01)
    assert all(b >= a for a, b in zip(curve, curve[1:]))


def test_rag_fixes_only_information_and_finetuning_only_format():
    t = two_by_two(make_items())
    assert t["base"] == {"information": 0.0, "format": 0.0}
    assert t["+ RAG"]["information"] > 0.8 and t["+ RAG"]["format"] == 0.0
    assert t["+ finetune"]["information"] == 0.0 and t["+ finetune"]["format"] == 1.0
    assert t["both"]["information"] == t["+ RAG"]["information"] and t["both"]["format"] == 1.0


def test_diagnose_failure_and_fake_assistant():
    q = "What is the capital of France?"
    assert diagnose_failure(FakeAssistant()(q), "paris") == "behaviour"
    assert diagnose_failure(FakeAssistant(finetuned=True)(q), "paris") is None
    assert diagnose_failure("I don't know based on the provided sources.", "$2.40") == "information"
    assert len(GENERAL_KNOWLEDGE) == 8 and build_retriever().retrieve("single adult fare", 1)


def test_usefulness_check():
    res = usefulness_check({"quality": 0.93, "p95_latency_s": 4.0, "cost_per_request": 0.02},
                           {"quality": ("min", 0.9), "p95_latency_s": ("max", 3.0), "cost_per_request": ("max", 0.05)})
    assert res == {"quality": True, "p95_latency_s": False, "cost_per_request": True}
    assert math.isclose(0.2 * 0.8 ** 3, 0.1024)
