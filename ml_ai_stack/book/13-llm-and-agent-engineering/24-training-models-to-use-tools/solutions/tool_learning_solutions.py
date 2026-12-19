"""Solutions to the exercises of chapter 13.24."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tool_learning import CALL, END, EOS, RES, answer_loss, calculator, loss_mask  # noqa: E402


def trained_characters(trace: str) -> str:
    """Targets are characters 1..T-1. The question '12*34=' and the result '408' are masked, so the trained
    characters are '[12*34|' then ']408' and the end-of-line."""
    return "".join(c for c, w in zip(trace[1:], loss_mask(trace)) if w)


def gain_from_probs(p_without: float, p_with: float) -> float:
    """gain = -ln p_without - (-ln p_with) = ln(0.9 / 0.002) = 6.11 nats, far above tau = 2: keep the call."""
    return math.log(p_with) - math.log(p_without)


def error_recovery_trace(q: str, answer: int, bad_expr: str) -> str:
    """A failed call, the tool's error, a corrected call and the answer.

    Without such traces the model has never seen what to do after an error, and in production it tends to
    copy the error into its answer or repeat the same bad call. The error 'E' and the correct result are both
    written by the tool, so both are masked; the model is trained on the two calls and the answer.
    """
    expr = q[:-1]
    return f"{q}{CALL}{bad_expr}{RES}{calculator(bad_expr)}{END}{CALL}{expr}{RES}{calculator(expr)}{END}{answer}{EOS}"


def coverage(p: float, k: int) -> float:
    """P(at least one of k independent samples is correct) = 1 - (1 - p)^k."""
    return 1 - (1 - p) ** k


def samples_needed(p: float, target: float) -> int:
    """Smallest k with 1 - (1-p)^k >= target: k = ceil(ln(1-target) / ln(1-p)). For p = 0.1, target 0.95: 29."""
    return math.ceil(math.log(1 - target) / math.log(1 - p) - 1e-12)


def strict_gain(model, q: str, answer: int) -> float:
    """L- = min(loss with no call, loss with the call but no result); gain = L- - loss with call and result.

    A call whose mere presence helps (for example because the model has learned that answers after a call
    tend to be long numbers) lowers the loss even with no result; the simple gain credits the call for
    that. The strict gain only credits the information the tool returned.
    """
    expr = q[:-1]
    a = str(answer)
    no_call = answer_loss(model, q, a)
    call_no_result = answer_loss(model, f"{q}{CALL}{expr}{RES}{END}", a)
    full = answer_loss(model, f"{q}{CALL}{expr}{RES}{calculator(expr)}{END}", a)
    return min(no_call, call_no_result) - full
