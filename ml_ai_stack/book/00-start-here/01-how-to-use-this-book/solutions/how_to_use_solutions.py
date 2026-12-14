"""Reference solutions for the chapter 0.1 exercises.

Exercise 1 (by hand). 2026-03-01 wrong -> box 0, due 03-02.
03-02 right -> box 1, due 03-04. 03-04 right -> box 2, due 03-08.
03-08 right -> box 3, due 03-16.

Exercise 3 (why the load grows slowly). Each card's gaps double (2, 4, 8, 16,
... days), so a card added k days ago is reviewed only about log2(k) times so
far. The deck grows linearly, but on a given day only the cards whose doubling
schedule lands on that day are due. Because the gaps stop growing at 32 days,
in the long run the load still grows, but only by about 1/32 of the new cards
per day.

Exercise 4 (quality 4). With q = 4, 5 - q = 1 and the change is
0.1 - 1 * (0.08 + 0.02) = 0. Quality 5 adds 0.1, quality 3 subtracts 0.14.
Five answers of quality 4 from (0, 0, 2.5) give intervals 1, 6, 15, 38, 95.

Exercise 5 (example plan). Fast track, 10 h/week: Monday, Tuesday, Thursday
and Saturday, 2 h each (8 h of reading), plus 15 min of Anki every morning.
Parts 0 to 2 hold 6 + 9 + 13 = 28 Core chapters: weeks_needed(28, 2, 8) = 7 weeks.
"""
from __future__ import annotations

import math

from spaced_repetition import INTERVALS


def answer_text(question: dict) -> str:
    """The text of the correct choice; `answer` is a 0-based index."""
    return question["choices"][question["answer"]]


def reviews_per_day(new_per_day: int, days: int,
                    intervals: tuple[int, ...] = INTERVALS) -> list[int]:
    """Reviews due on each day if every answer is correct."""
    load = [0] * days
    for start in range(days):           # the day a batch of cards is added
        day, box = start, 0
        while day < days:
            load[day] += new_per_day
            box = min(box + 1, len(intervals) - 1)  # correct: move up a box
            day += intervals[box]                   # and wait that box's interval
    return load


def sm2(quality: int, repetitions: int, interval: int, ef: float) -> tuple[int, int, float]:
    """One SM-2 update. Returns (repetitions, interval in days, easiness factor)."""
    if not 0 <= quality <= 5:
        raise ValueError("quality must be between 0 and 5")
    if quality < 3:
        return 0, 1, ef
    if repetitions == 0:
        interval = 1
    elif repetitions == 1:
        interval = 6
    else:
        interval = math.ceil(interval * ef)
    d = 5 - quality
    ef = max(1.3, ef + 0.1 - d * (0.08 + d * 0.02))
    return repetitions + 1, interval, ef
