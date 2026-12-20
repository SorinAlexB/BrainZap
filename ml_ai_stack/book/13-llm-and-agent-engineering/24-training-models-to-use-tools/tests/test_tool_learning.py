import random

import pytest
import torch

from tool_learning import (CALL, CHAT_SCHEMA, EOS, END, RES, batchify, calculator, decode, direct_trace, encode,
                           final_answer, loss_mask, made_call, make_questions, new_model, run, to_chat_record,
                           tool_trace, toolformer_filter, train_on, valid_call, answer_loss)


def test_calculator_against_python():
    rng = random.Random(0)
    for _ in range(200):
        a, b, c = rng.randint(0, 99), rng.randint(0, 99), rng.randint(0, 9)
        assert calculator(f"{a}*{b}+{c}") == str(a * b + c)
    for bad in ("", "1+", "*2", "1**2", "3-1", "x"):
        assert calculator(bad) == "E"
    assert calculator("07*3") == "21"


def test_loss_mask_masks_question_and_result():
    t = tool_trace("12*34=", 408)
    w = loss_mask(t)
    assert len(w) == len(t) - 1
    trained = "".join(c for c, x in zip(t[1:], w) if x)
    assert trained == "[12*34|]408" + EOS
    assert "".join(c for c, x in zip(t[1:], loss_mask(t, mask_tool_output=False)) if x) == "[12*34|408]408" + EOS


def test_batchify_shapes_and_padding():
    traces = [direct_trace("1+2=", 3), tool_trace("10*10=", 100)]
    x, y, w = batchify(traces)
    assert x.shape == y.shape == w.shape == (2, len(traces[1]) - 1)
    assert decode(x[0, :len(traces[0]) - 1]) == traces[0][:-1]
    assert w[0, len(traces[0]) - 1:].sum() == 0


def test_answer_parsing_and_validity():
    assert final_answer("17*23=[17*23|391]391\n") == "391"
    assert final_answer("3+4=7\n") == "7"
    assert made_call("17*23=[17*23|391]391\n") and not made_call("3+4=7\n")
    assert valid_call("17*23=[17*23|391]391\n") and not valid_call("17*23=[17*|E]0\n")
    assert valid_call("3+4=7\n")


def test_questions_are_reproducible_and_correct():
    qs = make_questions(50, seed=3)
    assert qs == make_questions(50, seed=3)
    for q, a, k in qs:
        assert calculator(q[:-1]) == str(a)
        assert ("*" in q) == (k == "hard")


def test_chat_record_validates():
    from jsonschema import validate
    rec = to_chat_record("12*3=", 36, call=True)
    validate(rec, CHAT_SCHEMA)
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert rec["messages"][2]["content"] == "36"


def test_short_training_learns_to_call_and_filter_prefers_hard():
    torch.set_num_threads(1)
    qs = make_questions(600, seed=0)
    model = train_on(new_model(0), [tool_trace(q, a) for q, a, _ in qs], steps=150, batch=32)
    out = run(model, ["12*34=", "56*78="])
    assert all(o.startswith(q + CALL) for o, q in zip(out, ["12*34=", "56*78="]))
    _, gains = toolformer_filter(model, [("12*34=", 408, "hard")], tau=0.0)
    assert gains[0] == pytest.approx(answer_loss(model, "12*34=", "408") -
                                     answer_loss(model, "12*34=[12*34|408]", "408"))
