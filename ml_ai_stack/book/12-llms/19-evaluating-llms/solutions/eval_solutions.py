"""Solutions to the exercises of chapter 12.19."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from eval_metrics import expected_estimates, pass_at_k  # noqa: E402


def exercise1_pass_at_k_by_hand() -> float:
    """n = 5 samples, c = 2 correct, k = 3.

    Choose 3 of 5 samples: C(5,3) = 10 subsets. A subset has no correct sample only if
    all 3 come from the 3 wrong ones: C(3,3) = 1 subset. So pass@3 = 1 - 1/10 = 0.9.

    The plug-in 1 - (1 - c/n)^k would be 1 - 0.6^3 = 0.784. It is biased because
    (1 - x)^k is convex in x: by Jensen's inequality E[(1 - c/n)^k] >= (1 - p)^k,
    so the plug-in underestimates pass@k on average.
    """
    return pass_at_k(5, 2, 3)


def exercise2_em_f1_by_hand() -> dict[str, float]:
    """'the red car' vs 'a red car': both normalise to 'red car', so EM = 1 and F1 = 1.

    'red sports car' vs 'red car': 2 shared tokens, precision 2/3, recall 2/2,
    F1 = 2 * (2/3) * 1 / (2/3 + 1) = 0.8.
    """
    return {"em_articles": 1.0, "f1_extra_word": 0.8}


def bits_per_byte(total_nll_nats: float, text: str) -> float:
    """Exercise 3: total NLL in nats, converted to bits, per UTF-8 byte of the text.

    Two models with different tokenizers see different numbers of tokens for the same
    text, so their per-token perplexities cannot be compared. The total NLL of the same
    text divided by its byte count can.
    """
    import math
    n_bytes = len(text.encode("utf-8"))
    if n_bytes == 0:
        raise ValueError("empty text")
    return total_nll_nats / math.log(2) / n_bytes


def both_orders_record(verdicts: Sequence[tuple[bool, bool]]) -> dict[str, float]:
    """Exercise 4: win/tie/loss rates of A from verdicts given in both orders.

    Each item is (a_wins_when_shown_first, a_wins_when_shown_second). A wins if it wins both,
    loses if it loses both, and the pair is a tie when the two verdicts disagree.
    """
    if not verdicts:
        raise ValueError("no verdicts")
    n = len(verdicts)
    win = sum(x and y for x, y in verdicts) / n
    loss = sum((not x) and (not y) for x, y in verdicts) / n
    return {"win": win, "tie": 1 - win - loss, "loss": loss}


def exercise5_unbiasedness_gap(p: float, n: int, k: int) -> float:
    """|E[unbiased estimate] - (1 - (1 - p)^k)|, which is zero up to rounding.

    Proof: C(n-c, k) / C(n, k) is the probability that a uniformly random k-subset of the
    n samples contains only wrong ones. Draw n iid samples, then pick a random k of them:
    those k are themselves k iid samples, so they are all wrong with probability (1 - p)^k,
    whatever n is. Taking the expectation over c gives E[C(n-c,k)/C(n,k)] = (1 - p)^k.
    """
    unbiased, _ = expected_estimates(p, n, k)
    return abs(unbiased - (1 - (1 - p) ** k))
