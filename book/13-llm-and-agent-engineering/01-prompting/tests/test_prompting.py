import math
import random

import pytest

from prompting import (DEV, EXAMPLES, LABELS, TEST, TICKETS, FakeTriageModel, evaluate,
                       mcnemar_exact, parse_lenient, parse_strict, split_input, wilson_interval)
from prompting_solutions import (confusion_matrix, min_items, order_sensitivity,
                                 paired_bootstrap_diff, select_on_dev)

SYSTEM = ("You are a support triage assistant. Classify the ticket into exactly one label: "
          "billing, technical, account, shipping. Reply with only the label.")


def zero(t, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": f"<ticket>{t}</ticket>"}]


def few(t, examples=EXAMPLES):
    msgs = [{"role": "system", "content": SYSTEM}]
    for x, lab in examples:
        msgs += [{"role": "user", "content": f"<ticket>{x}</ticket>"}, {"role": "assistant", "content": lab}]
    return msgs + [{"role": "user", "content": f"<ticket>{t}</ticket>"}]


def test_data_split_is_disjoint_and_balanced():
    assert len(TICKETS) == 60 and len(DEV) == 20 and len(TEST) == 40
    assert not set(DEV) & set(TEST)
    for lab in LABELS:
        assert sum(g == lab for _, g in TICKETS) == 15
    assert not {t for t, _ in EXAMPLES} & {t for t, _ in TICKETS}


def test_fake_model_is_deterministic_and_counts_calls():
    m1, m2 = FakeTriageModel(), FakeTriageModel()
    outs1 = [m1(zero(t)) for t, _ in TEST]
    outs2 = [m2(zero(t)) for t, _ in TEST]
    assert outs1 == outs2 and m1.calls == len(TEST)


def test_fake_model_format_behaviour():
    m = FakeTriageModel(flip_rate=0.0)
    assert m(zero("I forgot my password.")) == "account"
    chatty = m(zero("I forgot my password.", SYSTEM.replace(" Reply with only the label.", "")))
    assert parse_strict(chatty) is None and parse_lenient(chatty) == "account"
    free = m([{"role": "user", "content": "What is it about?\nI forgot my password."}])
    assert parse_lenient(free) is None


def test_fake_model_biases():
    m = FakeTriageModel(flip_rate=0.0)
    clueless = "Nothing happens when I press save."
    assert m(zero(clueless)) == "billing"            # first label listed
    assert m(few(clueless)) == "shipping"            # label of the last example
    assert m(few(clueless, EXAMPLES[::-1])) == "billing"


def test_fake_model_rejects_bad_conversation():
    with pytest.raises(ValueError):
        FakeTriageModel()([{"role": "system", "content": "x"}])


def test_split_input():
    assert split_input("Do it.\n<ticket>abc</ticket>") == ("Do it.\n", "abc")
    assert split_input("line one\nline two") == ("line one", "line two")


def test_parsers():
    assert parse_strict("  Billing \n") == "billing"
    assert parse_strict("billing.") is None
    assert parse_lenient("Reasoning: x.\nAnswer: shipping") == "shipping"
    assert parse_lenient("billing or account") is None


def test_evaluate_counts_parse_failures_as_wrong():
    r = evaluate(lambda t: [{"role": "user", "content": f"What?\n{t}"}], FakeTriageModel(), DEV)
    assert r.accuracy == 0.0 and r.parse_rate == 0.0 and r.n == 20


def test_few_shot_beats_zero_shot_on_test():
    m = FakeTriageModel()
    z, f = evaluate(zero, m, TEST), evaluate(few, m, TEST)
    assert (sum(z.correct), sum(f.correct)) == (20, 29)
    b, c, p = mcnemar_exact(z.correct, f.correct)
    assert (b, c) == (2, 11) and p == pytest.approx(0.0224609375)


@pytest.mark.parametrize("k,n", [(0, 10), (3, 10), (29, 40), (40, 40), (1, 1)])
def test_wilson_matches_statsmodels(k, n):
    sm = pytest.importorskip("statsmodels.stats.proportion")
    lo, hi = sm.proportion_confint(k, n, method="wilson")
    mine = wilson_interval(k, n)
    assert mine[0] == pytest.approx(lo, abs=1e-12) and mine[1] == pytest.approx(hi, abs=1e-12)


def test_mcnemar_matches_statsmodels():
    from statsmodels.stats.contingency_tables import mcnemar
    rng = random.Random(1)
    for _ in range(20):
        a = [rng.random() < 0.6 for _ in range(50)]
        b = [rng.random() < 0.7 for _ in range(50)]
        nb = sum(x and not y for x, y in zip(a, b))
        nc = sum(y and not x for x, y in zip(a, b))
        table = [[sum(x and y for x, y in zip(a, b)), nb], [nc, sum(not x and not y for x, y in zip(a, b))]]
        assert mcnemar_exact(a, b)[2] == pytest.approx(mcnemar(table, exact=True).pvalue)
    assert mcnemar_exact([True], [True]) == (0, 0, 1.0)
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])


def test_confusion_matrix_sums_to_n():
    m = FakeTriageModel()
    r = evaluate(zero, m, TEST)
    cm = confusion_matrix(TEST, r.predictions)
    assert sum(sum(row.values()) for row in cm.values()) == 40
    assert sum(cm[g][g] for g in LABELS) == sum(r.correct)
    assert sum(cm[g]["billing"] for g in LABELS if g != "billing") == 19


def test_paired_bootstrap():
    m = FakeTriageModel()
    z, f = evaluate(zero, m, TEST), evaluate(few, m, TEST)
    d, lo, hi = paired_bootstrap_diff(z.correct, f.correct, n_boot=2000, seed=0)
    assert d == pytest.approx(0.225) and lo < d < hi and lo > 0
    assert paired_bootstrap_diff([True] * 5, [True] * 5) == (0.0, 0.0, 0.0)


def test_order_sensitivity():
    out = order_sensitivity(lambda t, ex: few(t, ex), FakeTriageModel(), EXAMPLES, TEST)
    assert out["n_orders"] == 24 == math.factorial(4)
    assert out["min"] <= out["mean"] <= out["max"]


def test_min_items_and_selection():
    assert min_items(0.7, 0.05) == 323
    assert min_items(0.5, 0.1) == 97
    cands = {"a": zero, "b": lambda t: zero(t, "Label this support ticket as billing, technical, "
                                              "account, or shipping. Write only the label.")}
    out = select_on_dev(cands, FakeTriageModel(), DEV, TEST)
    assert out["dev"] == max(out["all_dev"].values())


# ---------------------------------------------------------------- prompt components and chains (Steps 8 and 9)

def test_each_writer_component_controls_its_own_property():
    from prompt_chains import COMPONENTS, FakeWriter, build_prompt, check_reply
    w, full = FakeWriter(), list(COMPONENTS)
    assert all(check_reply(w(build_prompt(full))).values())
    for drop in full:
        props = check_reply(w(build_prompt([c for c in full if c != drop])))
        assert [k for k, v in props.items() if not v] == [drop]


def test_length_limit_honoured_and_default_is_longer():
    from prompt_chains import FakeWriter, build_prompt
    w = FakeWriter()
    short = w(build_prompt(["length"]))
    default = w(build_prompt([]))
    assert len(short.split()) < len(default.split()) and len(short.split()) <= 45


def test_long_prompt_drops_the_third_task_and_a_chain_does_not():
    from prompt_chains import FakeChainModel, Link, run_chain
    m = FakeChainModel(error_rate=0.0)
    note = "Order 1234: the kettle arrived cracked."
    out = m([{"role": "user", "content": f"1. Extract the order number and item.\n2. Classify the problem.\n3. Write a reply.\n<note>{note}</note>"}])
    assert "order=1234" in out and "kind=damaged" in out and "Reply:" not in out
    assert m.log[-1]["tasks"] == 3 and m.log[-1]["done"] == 2
    links = [Link("extract", lambda s: f"1. Extract the order number and item.\n<note>{s['note']}</note>", 40),
             Link("draft", lambda s: f"1. Write a short reply.\nfacts: {s['extract']}", 60, 0.7)]
    state = run_chain(m, links, note)
    assert set(state) == {"note", "extract", "draft"} and "1234" in state["draft"]       # every intermediate is kept
    assert (m.log[-1]["max_tokens"], m.log[-1]["temperature"]) == (60, 0.7)


def test_validation_link_catches_a_planted_error():
    from prompt_chains import FakeChainModel, make_notes, validated_extract
    m = FakeChainModel(error_rate=1.0)                      # every unchecked extraction is wrong
    for text, truth in make_notes(10, seed=1):
        plain = m([{"role": "user", "content": f"1. Extract the order number and item.\n<note>{text}</note>"}])
        assert f"order={truth['order']}" not in plain or truth["order"] == truth["order"][::-1]
        v = validated_extract(m, text)
        assert f"order={truth['order']}" in v["extract"]
        assert v["retries"] in {"0", "1"}


def test_parallel_then_merge_reads_all_outputs():
    from prompt_chains import FakeChainModel, Link, run_parallel_then_merge
    m = FakeChainModel(error_rate=0.0)
    note = "Order 5555: the lamp is two weeks late."
    a = Link("classify", lambda s: f"1. Classify the problem.\n<note>{s['note']}</note>", 20)
    b = Link("urgency", lambda s: f"1. Is this urgent?\n<note>{s['note']}</note>", 20)
    merge = Link("draft", lambda s: f"1. Write a reply.\nfacts: {s['extract']} {s['classify']} {s['urgency']}", 60)
    state = run_parallel_then_merge(m, [a, b], merge, {"note": note, "extract": "order=5555; item=lamp"})
    assert state["urgency"] == "urgency=high" and "Marked urgent" in state["draft"] and "5555" in state["draft"]
    assert len(m.log) == 3
