import json
import random

import pytest

from structured_output import (EMAILS, END, MEETING_SCHEMA, FakeJSONModel, check_reply,
                               constrained_greedy, extract_json, generate_structured,
                               meeting_messages, unconstrained_greedy, validate)
from structured_output_solutions import (INVOICE_SCHEMA, attempts_curve, cheap_fix,
                                         constrained_greedy_tokens, extract_all_json, is_valid)


def test_extract_json_cases():
    assert extract_json('x {"a": "}"} y') == '{"a": "}"}'
    assert extract_json('```json\n[1, {"b": 2}]\n```') == '[1, {"b": 2}]'
    assert extract_json('say "hi" then {"q": "say \\"}\\" now"}') == '{"q": "say \\"}\\" now"}'
    for bad in ["no json here", '{"a": 1']:
        with pytest.raises(ValueError):
            extract_json(bad)


def test_validator_basic_errors():
    good = {"title": "x", "date": "2026-01-01", "attendees": ["A"], "priority": "low", "duration_minutes": 5}
    assert validate(good, MEETING_SCHEMA) == []
    assert validate({**good, "duration_minutes": True}, MEETING_SCHEMA) == [
        "$.duration_minutes: expected integer, got boolean"]
    assert validate({**good, "duration_minutes": 5.0}, MEETING_SCHEMA) == []
    assert validate({**good, "duration_minutes": 481}, MEETING_SCHEMA) == [
        "$.duration_minutes: 481 is greater than maximum 480"]
    assert validate({**good, "attendees": []}, MEETING_SCHEMA) == [
        "$.attendees: needs at least 1 items, has 0"]
    assert validate([1], {"type": ["object", "null"]}) == ["$: expected object or null, got array"]
    assert validate(None, {"type": ["object", "null"]}) == []


def _random_doc(rng, depth=0):
    kind = rng.choice(["str", "int", "float", "bool", "null", "list", "dict"] if depth < 2 else ["str", "int", "bool"])
    if kind == "str":
        return rng.choice(["", "a", "2026-03-04", "hello world", "urgent", "low"])
    if kind == "int":
        return rng.randint(-10, 600)
    if kind == "float":
        return rng.choice([1.0, 2.5, -0.5, 30.0])
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "null":
        return None
    if kind == "list":
        return [_random_doc(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    keys = ["title", "date", "attendees", "priority", "duration_minutes", "room",
            "vendor", "currency", "total", "lines"]
    return {k: _random_doc(rng, depth + 1) for k in rng.sample(keys, rng.randint(0, 6))}


SCHEMAS = [MEETING_SCHEMA, INVOICE_SCHEMA,
           {"type": "array", "items": {"type": ["integer", "string"], "maxLength": 3}, "maxItems": 2},
           {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 100},
           {"const": "low"},
           {"type": "object", "additionalProperties": {"type": "integer"}}]


def test_validator_agrees_with_jsonschema_on_random_documents():
    jsonschema = pytest.importorskip("jsonschema")
    rng = random.Random(0)
    for schema in SCHEMAS:
        checker = jsonschema.Draft202012Validator(schema)
        for _ in range(400):
            doc = _random_doc(rng)
            assert is_valid(doc, schema) == checker.is_valid(doc), (schema, doc)


def test_fake_model_and_repair_loop_counts():
    model = FakeJSONModel()
    results = [generate_structured(model, meeting_messages(e), MEETING_SCHEMA) for e, _, _ in EMAILS]
    assert [r.attempts for r in results] == [1, 1, 2, 2, 2, 2, 3, 2, 3, 1, 2, 1]
    assert sum(r.ok for r in results) == 11
    assert sum(r.ok and r.data == g for r, (_, g, _) in zip(results, EMAILS)) == 10
    stubborn = results[8]
    assert not stubborn.ok and len(stubborn.errors) == 3 and stubborn.data is None


def test_repair_loop_message_shape_and_argument_check():
    r = generate_structured(FakeJSONModel(), meeting_messages(EMAILS[3][0]), MEETING_SCHEMA)
    assert [m["role"] for m in r.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert "$.attendees" in r.messages[3]["content"]
    with pytest.raises(ValueError):
        generate_structured(FakeJSONModel(), [], MEETING_SCHEMA, max_attempts=0)


def test_constrained_decoding():
    def scores(prefix):
        want = "Positive."
        sc = {c: 0.0 for c in "abcdefghijklmnopqrstuvwxyzPN."}
        sc[END] = 0.0
        if len(prefix) < len(want):
            sc[want[len(prefix)]] = 2.0
            sc[want[len(prefix)].lower()] = 1.0
        else:
            sc[END] = 2.0
        return sc
    assert unconstrained_greedy(scores) == "Positive."
    allowed = ["positive", "negative", "neutral"]
    assert constrained_greedy(scores, allowed) == "positive"
    # whatever the scores, the output is always allowed
    rng = random.Random(3)
    for _ in range(50):
        table = {}
        def rand_scores(prefix):
            return table.setdefault(prefix, {**{c: rng.random() for c in "abcdefghijklmnopqrstuvwxyz"}, END: rng.random()})
        assert constrained_greedy(rand_scores, allowed) in allowed


def test_extract_all_json():
    assert extract_all_json('a {"x": 1} b [2, 3] c {bad} d {"y": "}"}') == [{"x": 1}, [2, 3], {"y": "}"}]
    assert extract_all_json("nothing") == []


def test_invoice_schema():
    good = {"vendor": "Acme", "currency": "EUR", "total": 12.5,
            "lines": [{"description": "pens", "amount": 12.5}]}
    assert validate(good, INVOICE_SCHEMA) == []
    assert validate({**good, "currency": "JPY"}, INVOICE_SCHEMA)
    assert validate({**good, "lines": []}, INVOICE_SCHEMA)
    assert validate({**good, "lines": [{"description": "x"}]}, INVOICE_SCHEMA) == [
        "$.lines[0]: missing required property 'amount'"]


def test_cheap_fix():
    assert json.loads(cheap_fix('{"a": [1, 2,], }')) == {"a": [1, 2]}
    assert json.loads(cheap_fix("{'a': 'b'}")) == {"a": "b"}
    assert cheap_fix('{"name": "O\'Brien"}') == '{"name": "O\'Brien"}'
    fake = FakeJSONModel()
    for i in (2, 6):  # the trailing-comma email and the single-quotes email
        reply = fake(meeting_messages(EMAILS[i][0]))
        assert check_reply(reply, MEETING_SCHEMA)[1][0].startswith("not valid JSON")
        errors = check_reply(cheap_fix(reply), MEETING_SCHEMA)[1]
        assert not any(e.startswith("not valid JSON") for e in errors)


def test_attempts_curve():
    rows = attempts_curve(FakeJSONModel(), EMAILS, meeting_messages, MEETING_SCHEMA, max_k=4)
    assert [r[1] for r in rows] == [4, 10, 11, 11]
    assert rows[0][2] == 1.0 and rows[-1][2] > rows[-2][2]


def test_constrained_greedy_tokens():
    vocab = ["pos", "itive", "neg", "ative", "neu", "tral", "p", "n", "."]
    prefs = {"": "pos", "pos": "itive", "positive": "."}
    def scores(prefix):
        sc = {t: 0.0 for t in vocab}
        sc[END] = 0.5
        if prefix in prefs:
            sc[prefs[prefix]] = 1.0
        return sc
    assert constrained_greedy_tokens(scores, ["positive", "negative", "neutral"], vocab) == "positive"
    with pytest.raises(ValueError):
        constrained_greedy_tokens(scores, ["xyz"], vocab)
