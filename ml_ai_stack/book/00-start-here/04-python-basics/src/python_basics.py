"""Small programs built from Python basics (chapter 0.4): score summaries and word counts."""
from __future__ import annotations


def mean(xs: list[float]) -> float:
    """Arithmetic mean: the sum divided by how many values there are."""
    if len(xs) == 0:
        raise ValueError("mean of an empty list")
    return sum(xs) / len(xs)


def median(xs: list[float]) -> float:
    """Middle value of the sorted list; the mean of the two middle values if the length is even."""
    if len(xs) == 0:
        raise ValueError("median of an empty list")
    s = sorted(xs)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2


def letter_grade(score: float) -> str:
    """A for 90 and above, B for 80-89, C for 70-79, D for 60-69, F below 60."""
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    else:
        return "F"


def summarize_scores(scores: dict[str, float]) -> dict:
    """Mean, median, best and worst student, and how many got each letter grade."""
    values = list(scores.values())
    # key=scores.get: compare the names by their score (0.5 explains passing functions)
    best = max(scores, key=scores.get)
    worst = min(scores, key=scores.get)
    grades: dict[str, int] = {}
    for s in values:
        g = letter_grade(s)
        grades[g] = grades.get(g, 0) + 1
    return {"mean": mean(values), "median": median(values),
            "best": best, "worst": worst, "grades": grades}


def word_counts(text: str) -> dict[str, int]:
    """How often each word appears, ignoring case and the punctuation .,;:!?"'()"""
    counts: dict[str, int] = {}
    for raw in text.lower().split():
        word = raw.strip(".,;:!?\"'()")
        if word:
            counts[word] = counts.get(word, 0) + 1
    return counts


def top_words(counts: dict[str, int], k: int) -> list[tuple[str, int]]:
    """The k most frequent (word, count) pairs; ties are broken alphabetically."""
    return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
