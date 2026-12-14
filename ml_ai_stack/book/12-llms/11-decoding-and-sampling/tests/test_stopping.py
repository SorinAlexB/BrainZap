from stopping import ScriptedModel, generate, json_reply_ok

JSON = '{"name": "Ada", "tags": ["math", "code"], "age": 36}'


def run(target, **kw):
    m = ScriptedModel(target)
    return generate(m.step, m.token_text, [], eos_id=m.eos_id, **kw)


def test_eos_ends_generation():
    assert run("hello", max_new_tokens=50) == ("hello", "eos")


def test_stop_sequence_is_excluded_and_may_span_tokens():
    assert run("abc END def", max_new_tokens=50, stop_sequences=["END"]) == ("abc ", "stop_sequence")
    assert run("one\ntwo", max_new_tokens=50, stop_sequences=["\n"]) == ("one", "stop_sequence")


def test_earliest_stop_sequence_wins():
    assert run("aXbYc", max_new_tokens=50, stop_sequences=["Y", "X"])[0] == "a"


def test_max_tokens_truncates():
    text, why = run("abcdefghij", max_new_tokens=4)
    assert (text, why) == ("abcd", "max_tokens")


def test_truncated_json_fails_validation_and_full_passes():
    cut, why = run(JSON, max_new_tokens=30)
    assert why == "max_tokens" and not json_reply_ok(cut, ["name"])
    full, why = run(JSON, max_new_tokens=100)
    assert why == "eos" and json_reply_ok(full, ["name", "age"])


def test_missing_key_is_rejected():
    assert not json_reply_ok('{"a": 1}', ["b"]) and not json_reply_ok("[1]", [])
