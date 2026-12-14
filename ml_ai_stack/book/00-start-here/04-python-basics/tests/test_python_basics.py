import math
import random
import statistics
from collections import Counter

import numpy as np
import pytest

from python_basics import letter_grade, mean, median, summarize_scores, top_words, word_counts
from python_basics_solutions import (dedupe, fizzbuzz, hot_days, matmul, running_mean,
                                     to_fahrenheit, transpose)


def test_mean_and_median_match_statistics():
    rng = random.Random(0)
    for n in range(1, 30):
        xs = [rng.uniform(-100, 100) for _ in range(n)]
        assert mean(xs) == pytest.approx(statistics.mean(xs))
        assert median(xs) == pytest.approx(statistics.median(xs))
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        median([])


def test_letter_grade_boundaries():
    cases = {100: "A", 90: "A", 89.9: "B", 80: "B", 79: "C", 70: "C", 69: "D", 60: "D", 59.99: "F", 0: "F"}
    for score, grade in cases.items():
        assert letter_grade(score) == grade


def test_summarize_scores():
    s = summarize_scores({"Ana": 92, "Ben": 78, "Chen": 85, "Dora": 61, "Eli": 55, "Fay": 88})
    assert s["mean"] == pytest.approx(76.5) and s["median"] == 81.5
    assert (s["best"], s["worst"]) == ("Ana", "Eli")
    assert s["grades"] == {"A": 1, "B": 2, "C": 1, "D": 1, "F": 1}


def test_word_counts_match_counter():
    text = "The cat sat. THE cat! (a) 'dog' dog, dog?"
    counts = word_counts(text)
    assert counts == {"the": 2, "cat": 2, "sat": 1, "a": 1, "dog": 3}
    assert counts == dict(Counter(w.strip(".,;:!?\"'()") for w in text.lower().split()))
    assert word_counts("") == {} and word_counts("... !!") == {}


def test_top_words_ties_alphabetical():
    counts = {"b": 2, "a": 2, "c": 5, "d": 1}
    assert top_words(counts, 3) == [("c", 5), ("a", 2), ("b", 2)]
    assert top_words(counts, 10) == [("c", 5), ("a", 2), ("b", 2), ("d", 1)]


def test_exercise_1_predictions():
    assert (17 // 5, 17 % 5, -17 // 5) == (3, 2, -4)
    assert ("data"[1:3], "data"[-2:]) == ("at", "ta")
    assert ([1, 2, 3] * 2, len("a b")) == ([1, 2, 3, 1, 2, 3], 3)
    x = [1, 2]
    y = x
    y.append(3)
    assert x == [1, 2, 3]
    assert 3 == 3.0 and "3" != 3


def test_temperatures():
    assert to_fahrenheit(0) == 32 and to_fahrenheit(100) == 212
    assert to_fahrenheit(-40) == -40
    assert math.isclose(to_fahrenheit(37), 98.6)
    temps = [18.5, 22.0, 31.2, 29.9, 35.0]
    assert hot_days(temps, 30) == 2 and hot_days(temps, 35.0) == 0 and hot_days([], 0) == 0


def test_fizzbuzz():
    out = fizzbuzz(15)
    assert out[:5] == ["1", "2", "Fizz", "4", "Buzz"]
    assert out[14] == "FizzBuzz" and len(out) == 15
    assert fizzbuzz(0) == []
    big = fizzbuzz(300)
    assert big.count("FizzBuzz") == 20 and big.count("Fizz") == 80 and big.count("Buzz") == 40


def test_dedupe():
    assert dedupe([3, 1, 3, 2, 1]) == [3, 1, 2]
    assert dedupe([]) == [] and dedupe(["a", "a"]) == ["a"]
    rng = random.Random(1)
    items = [rng.randint(0, 9) for _ in range(100)]
    assert dedupe(items) == list(dict.fromkeys(items))


def test_running_mean():
    assert running_mean([2, 4, 6]) == [2, 3, 4]
    assert running_mean([]) == []
    xs = list(np.random.default_rng(0).normal(size=50))
    assert running_mean(xs) == pytest.approx(list(np.cumsum(xs) / np.arange(1, 51)))


def test_transpose_and_matmul_match_numpy():
    rng = np.random.default_rng(2)
    a = rng.integers(-5, 5, size=(3, 4)).tolist()
    b = rng.integers(-5, 5, size=(4, 2)).tolist()
    assert transpose(a) == np.array(a).T.tolist()
    assert matmul(a, b) == (np.array(a) @ np.array(b)).tolist()
    assert matmul([[1, 2], [3, 4]], [[5], [6]]) == [[17], [39]]
    assert transpose([]) == []
    with pytest.raises(ValueError):
        matmul(a, a)
