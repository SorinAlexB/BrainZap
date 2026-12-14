"""A tiny Leitner-box spaced-repetition scheduler and a quiz grader (chapter 0.1).

A card lives in a numbered box. Answer it correctly and it moves up one box,
so you see it again after a longer gap. Miss it and it drops back to box 0.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import yaml

# Days to wait before the next review, indexed by box number.
INTERVALS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class Card:
    """One flashcard and its place in the schedule."""

    front: str
    back: str
    box: int = 0
    due: date = date(2026, 1, 1)


def review(card: Card, correct: bool, today: date,
           intervals: tuple[int, ...] = INTERVALS) -> Card:
    """Return the card after one review on `today`.

    Correct: move up one box (capped at the last box). Wrong: back to box 0.
    The next due date is `today` plus the interval of the new box.
    """
    box = min(card.box + 1, len(intervals) - 1) if correct else 0
    return replace(card, box=box, due=today + timedelta(days=intervals[box]))


def due_cards(cards: list[Card], today: date) -> list[Card]:
    """Cards whose due date is today or earlier, most overdue first."""
    return sorted((c for c in cards if c.due <= today), key=lambda c: c.due)


def weeks_needed(n_chapters: int, hours_per_chapter: float, hours_per_week: float) -> int:
    """Whole weeks needed to finish `n_chapters` at a steady weekly pace."""
    if hours_per_week <= 0:
        raise ValueError("hours_per_week must be positive")
    total = n_chapters * hours_per_chapter
    weeks = int(total // hours_per_week)
    return weeks + (1 if total - weeks * hours_per_week > 1e-9 else 0)


def load_quiz(path: str | Path) -> list[dict]:
    """Read the `quiz:` list from a chapter's quiz.yaml."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return data.get("quiz", [])


def grade(questions: list[dict], answers: list[int]) -> tuple[int, list[int]]:
    """Return (number correct, 0-based indexes of the questions you missed).

    `answers[i]` is your 0-based choice for question i, the same convention
    quiz.yaml uses for its `answer` field.
    """
    if len(answers) != len(questions):
        raise ValueError(f"expected {len(questions)} answers, got {len(answers)}")
    missed = [i for i, (q, a) in enumerate(zip(questions, answers)) if q["answer"] != a]
    return len(questions) - len(missed), missed
