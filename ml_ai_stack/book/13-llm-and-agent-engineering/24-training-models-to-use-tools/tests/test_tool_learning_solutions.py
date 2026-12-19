import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from tool_learning_solutions import (coverage, error_recovery_trace, gain_from_probs, samples_needed, strict_gain,
                                     trained_characters)
from tool_learning import EOS, loss_mask, make_questions, new_model, tool_trace, train_on


def test_trained_characters():
    assert trained_characters(tool_trace("12*34=", 408)) == "[12*34|]408" + EOS


def test_gain_from_probs():
    assert gain_from_probs(0.002, 0.9) == pytest.approx(math.log(450))
    assert gain_from_probs(0.5, 0.5) == 0


def test_error_recovery_trace_masks_both_outputs():
    t = error_recovery_trace("12*34=", 408, "12*")
    assert t == "12*34=[12*|E][12*34|408]408" + EOS
    trained = "".join(c for c, w in zip(t[1:], loss_mask(t)) if w)
    assert trained == "[12*|][12*34|]408" + EOS


def test_coverage_and_samples():
    assert coverage(0.1, 1) == pytest.approx(0.1)
    assert coverage(0.5, 3) == pytest.approx(0.875)
    assert samples_needed(0.1, 0.95) == 29
    assert coverage(0.1, 29) >= 0.95 > coverage(0.1, 28)


def test_strict_gain_not_larger_than_simple():
    torch.set_num_threads(1)
    qs = make_questions(400, seed=0)
    model = train_on(new_model(0), [tool_trace(q, a) for q, a, _ in qs], steps=100, batch=32)
    from tool_learning import answer_loss
    simple = answer_loss(model, "12*34=", "408") - answer_loss(model, "12*34=[12*34|408]", "408")
    assert strict_gain(model, "12*34=", 408) <= simple + 1e-9
