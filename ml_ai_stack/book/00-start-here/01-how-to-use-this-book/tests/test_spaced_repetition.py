from datetime import date, timedelta
from pathlib import Path

import pytest

from how_to_use_solutions import answer_text, reviews_per_day, sm2
from spaced_repetition import INTERVALS, Card, due_cards, grade, load_quiz, review, weeks_needed

CHAPTER = Path(__file__).resolve().parent.parent


def test_correct_moves_up_and_caps_at_last_box():
    card = Card("f", "b")
    today = date(2026, 1, 1)
    boxes = []
    for _ in range(len(INTERVALS) + 3):
        card = review(card, True, today)
        boxes.append(card.box)
        assert card.due == today + timedelta(days=INTERVALS[card.box])
        today = card.due
    assert boxes == [1, 2, 3, 4, 5, 5, 5, 5, 5]


def test_wrong_resets_to_box_zero():
    card = Card("f", "b", box=4)
    out = review(card, False, date(2026, 5, 1))
    assert out.box == 0 and out.due == date(2026, 5, 2)
    assert card.box == 4  # the original is unchanged (frozen dataclass)


def test_exercise_1_by_hand_dates():
    card, today, seen = Card("f", "b"), date(2026, 3, 1), []
    for correct in [False, True, True, True]:
        card = review(card, correct, today)
        seen.append((today, card.box, card.due))
        today = card.due
    assert seen == [
        (date(2026, 3, 1), 0, date(2026, 3, 2)),
        (date(2026, 3, 2), 1, date(2026, 3, 4)),
        (date(2026, 3, 4), 2, date(2026, 3, 8)),
        (date(2026, 3, 8), 3, date(2026, 3, 16)),
    ]


def test_due_cards_filters_and_sorts():
    a = Card("a", "", due=date(2026, 1, 5))
    b = Card("b", "", due=date(2026, 1, 3))
    c = Card("c", "", due=date(2026, 1, 7))
    assert due_cards([a, b, c], date(2026, 1, 5)) == [b, a]
    assert due_cards([], date(2026, 1, 5)) == []


def test_weeks_needed_rounds_up():
    assert weeks_needed(10, 2, 5) == 4
    assert weeks_needed(10, 2, 7) == 3
    assert weeks_needed(0, 2, 5) == 0
    with pytest.raises(ValueError):
        weeks_needed(10, 2, 0)


def test_quiz_file_is_gradeable_and_answers_are_zero_based():
    qs = load_quiz(CHAPTER / "quiz.yaml")
    correct = [q["answer"] for q in qs]
    assert grade(qs, correct) == (len(qs), [])
    assert answer_text(qs[1]) == "C"
    with pytest.raises(ValueError):
        grade(qs, correct[:-1])


def test_reviews_per_day_matches_direct_simulation():
    days, new = 40, 3
    load = [0] * days
    for start in range(days):
        card, today = Card("x", "", due=date(2026, 1, 1) + timedelta(days=start)), None
        while (card.due - date(2026, 1, 1)).days < days:
            today = card.due
            load[(today - date(2026, 1, 1)).days] += new
            card = review(card, True, today)
    assert reviews_per_day(new, days) == load
    assert reviews_per_day(10, 8) == [10, 10, 20, 20, 20, 20, 30, 30]


def test_sm2_intervals_and_ef():
    state, intervals = (0, 0, 2.5), []
    for _ in range(5):
        state = sm2(4, *state)
        intervals.append(state[1])
    assert intervals == [1, 6, 15, 38, 95]
    assert state[2] == pytest.approx(2.5)
    assert sm2(5, 0, 0, 2.5)[2] == pytest.approx(2.6)
    assert sm2(3, 0, 0, 2.5)[2] == pytest.approx(2.36)


def test_sm2_forgetting_and_floor():
    assert sm2(2, 4, 50, 2.1) == (0, 1, 2.1)
    ef = 1.35
    for _ in range(3):
        _, _, ef = sm2(3, 2, 10, ef)
    assert ef == pytest.approx(1.3)
    with pytest.raises(ValueError):
        sm2(6, 0, 0, 2.5)
