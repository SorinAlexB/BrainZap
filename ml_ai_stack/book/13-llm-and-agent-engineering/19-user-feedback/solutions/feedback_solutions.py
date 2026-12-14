"""Solutions to the exercises of chapter 13.19."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from user_feedback import Conversation, length_bias_fit, make_preference_pairs, star_rating  # noqa: E402


def expected_measured_win_rate(w: float, b: float, randomise: bool) -> float:
    """A is on the right when not randomised: the left slot gains b, so A loses b. Randomised, A is on the left half the
    time (gains b) and on the right half the time (loses b): the biases cancel in expectation, with extra variance."""
    return w if randomise else w - b


def thumbs_selection(convs: list[Conversation]) -> dict[str, float]:
    thumbed = [c for c in convs if c.thumbs != 0]
    return {"thumbed_quality": float(np.mean([c.quality for c in thumbed])), "all_quality": float(np.mean([c.quality for c in convs])),
            "thumb_share": len(thumbed) / len(convs), "positive_thumb_share": float(np.mean([c.thumbs > 0 for c in thumbed])),
            "share_quality_above_half": float(np.mean([c.quality > 0.5 for c in convs]))}


def pair_sources(convs: list[Conversation]) -> dict[str, float]:
    ids = {c.prompt for c in convs if (c.regenerations or c.edited) and c.final_response != c.first_response}
    src = [c for c in convs if c.prompt in ids]
    n = len(src)
    return {"low": sum(c.quality < 0.4 for c in src) / n, "middle": sum(0.4 <= c.quality <= 0.7 for c in src) / n,
            "high": sum(c.quality > 0.7 for c in src) / n, "pairs": float(n)}


def estimate_leniency(convs: list[Conversation], stars: list[int]) -> float:
    unbiased = np.mean([1 + 4 * c.quality for c in convs])
    return float(np.mean(stars) - unbiased)


def exercise4(true_leniency: float = 0.4, n: int = 300, seed: int = 5) -> dict[str, float]:
    rng = random.Random(seed)
    convs = [Conversation(quality=rng.betavariate(2.2, 1.6)) for _ in range(n)]
    stars = [star_rating(c.quality, rng, true_leniency) for c in convs]
    return {"estimate": estimate_leniency(convs, stars), "true": true_leniency}


def length_advantage(coef: float, ratio: float) -> float:
    """P(longer wins at equal quality) = sigmoid(coef * ln(ratio))."""
    return 1.0 / (1.0 + math.exp(-coef * math.log(ratio)))


def exercise5(ratio: float = 1.3) -> dict[str, float]:
    fit = length_bias_fit()
    return {"predicted": length_advantage(fit["length_coef"], ratio), "at_half": length_advantage(fit["length_coef"], 1.0),
            "length_coef": fit["length_coef"]}
