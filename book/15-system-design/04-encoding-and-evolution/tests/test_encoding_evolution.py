import json
import random
import struct

import pytest

from encoding_evolution import (AVRO_VERSIONS, JSON_VERSIONS, PB_VERSIONS, PField, SchemaRegistry, avro_decode,
                                avro_encode, avro_resolve, can_read, compat_matrix, json_decode, json_encode,
                                json_read, json_write, long_decode, long_encode, msgpack_decode, msgpack_encode,
                                pb_decode, pb_encode, unzigzag, varint_decode, varint_encode, zigzag)
from encoding_evolution_solutions import (base64_size, classify_change, pb_field_number_problems,
                                          rolling_upgrade_failures, safe_json_integer, varint_size)

PERSON = {"userName": "Martin", "favoriteNumber": 1337, "interests": ["daydreaming", "hacking"]}
FULL = {**PERSON, "email": "m@example.org"}
VERSIONS = ["v1", "v2", "v3", "v4"]


def random_obj(rnd, depth=0):
    kinds = ["none", "bool", "int", "big", "neg", "float", "str"] + ([] if depth > 2 else ["list", "dict"])
    k = rnd.choice(kinds)
    return {"none": lambda: None, "bool": lambda: rnd.random() < 0.5, "int": lambda: rnd.randrange(0, 70000),
            "big": lambda: rnd.randrange(0, 1 << 64), "neg": lambda: -rnd.randrange(1, 1 << 63),
            "float": lambda: rnd.uniform(-1e6, 1e6), "str": lambda: "".join(rnd.choice("ab é漢") for _ in range(rnd.choice([0, 3, 31, 32, 300]))),
            "list": lambda: [random_obj(rnd, depth + 1) for _ in range(rnd.choice([0, 3, 16]))],
            "dict": lambda: {f"k{i}": random_obj(rnd, depth + 1) for i in range(rnd.choice([0, 2, 16]))}}[k]()


def test_json_roundtrip_and_compact():
    assert json_decode(json_encode(PERSON)) == PERSON
    assert b" " not in json_encode({"a": 1, "b": [1, 2]})
    assert len(json_encode(PERSON)) == 81


def test_msgpack_matches_specification_examples():
    assert msgpack_encode({"compact": True, "schema": 0}).hex() == "82a7636f6d70616374c3a6736368656d6100"
    assert msgpack_encode(1337) == b"\xcd\x05\x39" and msgpack_encode(-1) == b"\xff" and msgpack_encode(None) == b"\xc0"
    assert msgpack_encode(-33) == b"\xd0\xdf" and msgpack_encode(200) == b"\xcc\xc8"
    assert len(msgpack_encode(PERSON)) == 66


def test_msgpack_roundtrip_random_objects():
    rnd = random.Random(0)
    for _ in range(300):
        obj = random_obj(rnd)
        assert msgpack_decode(msgpack_encode(obj)) == obj


def test_msgpack_errors():
    with pytest.raises(TypeError):
        msgpack_encode({1, 2})
    with pytest.raises(OverflowError):
        msgpack_encode(1 << 64)
    with pytest.raises(ValueError):
        msgpack_decode(msgpack_encode(1) + b"x")


def test_varint_known_values_and_roundtrip():
    assert varint_encode(150) == b"\x96\x01" and varint_encode(0) == b"\x00" and varint_encode(300) == b"\xac\x02"
    assert len(varint_encode(-1)) == 10
    for n in [0, 1, 127, 128, 16383, 16384, 2**32, 2**63 - 1]:
        v, pos = varint_decode(varint_encode(n), 0)
        assert v == n and pos == len(varint_encode(n)) == varint_size(n)
    assert varint_size(-1) == 10


def test_zigzag_and_avro_long_examples():
    assert [zigzag(n) for n in [0, -1, 1, -2, 2]] == [0, 1, 2, 3, 4]
    assert long_encode(27) == b"\x36" and long_encode(-1) == b"\x01"
    for n in [0, 1, -1, 63, -64, 64, -65, 10**12, -(10**12), 2**62]:
        assert unzigzag(zigzag(n)) == n and long_decode(long_encode(n), 0) == (n, len(long_encode(n)))


PB = PB_VERSIONS["v2"]


def test_protobuf_spec_example_and_size():
    assert pb_encode([PField("a", 1, "int")], {"a": 150}).hex() == "089601"
    data = pb_encode(PB, PERSON)
    assert len(data) == 33 and pb_decode(PB, data) == PERSON


def test_protobuf_unknown_fields_skipped_and_defaults():
    data = pb_encode(PB_VERSIONS["v3"], FULL)
    assert pb_decode(PB_VERSIONS["v1"], data) == {"userName": "Martin", "favoriteNumber": 1337}
    assert pb_decode(PB_VERSIONS["v2"], pb_encode(PB_VERSIONS["v1"], PERSON))["interests"] == []
    with pytest.raises(ValueError):
        pb_decode(PB_VERSIONS["v3"], pb_encode(PB_VERSIONS["v2"], PERSON))      # required email missing
    neg = pb_decode([PField("n", 1, "int")], pb_encode([PField("n", 1, "int")], {"n": -5}))
    assert neg == {"n": -5}
    assert pb_decode([PField("b", 1, "bool")], pb_encode([PField("b", 1, "bool")], {"b": True})) == {"b": True}


def test_protobuf_skips_all_wire_types():
    data = bytes([(9 << 3) | 1]) + b"12345678" + bytes([(10 << 3) | 5]) + b"1234" + pb_encode([PField("a", 1, "int")], {"a": 7})
    assert pb_decode([PField("a", 1, "int")], data) == {"a": 7}


A2 = AVRO_VERSIONS["v2"]


def test_avro_spec_examples_and_size():
    schema = {"name": "T", "fields": [{"name": "a", "type": "long"}, {"name": "b", "type": "string"}]}
    assert avro_encode(schema, {"a": 27, "b": "foo"}).hex() == "3606666f6f"
    data = avro_encode(A2, PERSON)
    assert len(data) == 31 and avro_decode(A2, data) == PERSON
    nullable = {"name": "P", "fields": [{"name": "userName", "type": "string"}, {"name": "favoriteNumber", "type": ["null", "long"]},
                                          {"name": "interests", "type": {"type": "array", "items": "string"}}]}
    assert len(avro_encode(nullable, PERSON)) == 32


def test_avro_union_double_array_boolean_roundtrip():
    schema = {"name": "R", "fields": [
        {"name": "n", "type": ["null", "long"], "default": None}, {"name": "x", "type": "double"},
        {"name": "ok", "type": "boolean"}, {"name": "tags", "type": {"type": "array", "items": "string"}},
        {"name": "m", "type": ["null", "string"], "default": None}]}
    for rec in [{"n": None, "x": 2.5, "ok": True, "tags": [], "m": None},
                {"n": -9, "x": -1e300, "ok": False, "tags": ["a", "b"], "m": "hi"}]:
        assert avro_decode(schema, avro_encode(schema, rec)) == rec


def test_avro_wrong_schema_is_detected_or_silently_wrong():
    point = {"name": "P", "fields": [{"name": "x", "type": "long"}, {"name": "y", "type": "long"}]}
    swapped = {"name": "P", "fields": [{"name": "y", "type": "long"}, {"name": "x", "type": "long"}]}
    data = avro_encode(point, {"x": 1, "y": 2})
    assert avro_decode(swapped, data) == {"y": 1, "x": 2}                  # silently wrong
    with pytest.raises(ValueError):
        avro_decode(AVRO_VERSIONS["v1"], avro_encode(A2, PERSON))          # trailing bytes


def test_avro_resolution_defaults_skips_and_promotion():
    old_bytes = avro_encode(AVRO_VERSIONS["v1"], PERSON)
    assert avro_resolve(AVRO_VERSIONS["v1"], A2, old_bytes)["interests"] == []
    new_bytes = avro_encode(AVRO_VERSIONS["v3"], FULL)
    assert avro_resolve(AVRO_VERSIONS["v3"], AVRO_VERSIONS["v1"], new_bytes) == {"userName": "Martin", "favoriteNumber": 1337}
    w = {"name": "R", "fields": [{"name": "v", "type": "long"}]}
    r = {"name": "R", "fields": [{"name": "v", "type": "double"}]}
    assert avro_resolve(w, r, avro_encode(w, {"v": 3})) == {"v": 3.0}
    assert can_read(w, r)                                  # double -> long is not allowed
    reordered = {"name": "Person", "fields": list(reversed(AVRO_VERSIONS["v1"]["fields"]))}
    assert avro_resolve(AVRO_VERSIONS["v1"], reordered, old_bytes) == {"favoriteNumber": 1337, "userName": "Martin"}
    with pytest.raises(ValueError):
        avro_resolve(AVRO_VERSIONS["v1"], AVRO_VERSIONS["v3"], old_bytes)


def test_can_read_reports_reasons():
    assert can_read(AVRO_VERSIONS["v3"], AVRO_VERSIONS["v1"]) == ["field 'email' is missing from the data and has no default"]
    retyped = {"name": "Person", "fields": [{"name": "userName", "type": "long"}]}
    assert "changed type" in can_read(retyped, AVRO_VERSIONS["v1"])[0]


def test_schema_registry_pack_unpack():
    reg = SchemaRegistry()
    msg_old = reg.pack(AVRO_VERSIONS["v1"], PERSON)
    msg_new = reg.pack(AVRO_VERSIONS["v2"], PERSON)
    assert reg.register(AVRO_VERSIONS["v1"]) == 1 and reg.register(AVRO_VERSIONS["v2"]) == 2
    assert msg_old[:5] == b"\x00\x00\x00\x00\x01" and len(reg.schemas) == 2
    assert reg.unpack(AVRO_VERSIONS["v2"], msg_old) == {**PERSON, "interests": []}
    assert reg.unpack(AVRO_VERSIONS["v1"], msg_new) == {"userName": "Martin", "favoriteNumber": 1337}
    with pytest.raises(ValueError):
        reg.unpack(A2, b"\x01" + msg_old[1:])


def expected_matrix():
    ok = {("v1", "v1"), ("v1", "v2"), ("v1", "v4"), ("v2", "v1"), ("v2", "v2"), ("v2", "v4"),
          ("v3", "v1"), ("v3", "v2"), ("v3", "v3"), ("v3", "v4"), ("v4", "v4")}
    return {(w, r): (w, r) in ok for w in VERSIONS for r in VERSIONS}


def test_all_three_formats_break_in_the_same_places():
    reg = SchemaRegistry()
    json_m = compat_matrix(VERSIONS, lambda v, r: json_write(JSON_VERSIONS[v], r), lambda v, d: json_read(JSON_VERSIONS[v], d),
                           FULL, lambda v: list(JSON_VERSIONS[v]))
    pb_m = compat_matrix(VERSIONS, lambda v, r: pb_encode(PB_VERSIONS[v], r), lambda v, d: pb_decode(PB_VERSIONS[v], d),
                         FULL, lambda v: [f.name for f in PB_VERSIONS[v]])
    avro_m = compat_matrix(VERSIONS, lambda v, r: reg.pack(AVRO_VERSIONS[v], r), lambda v, d: reg.unpack(AVRO_VERSIONS[v], d),
                           FULL, lambda v: [f["name"] for f in AVRO_VERSIONS[v]["fields"]])
    assert json_m == pb_m == avro_m == expected_matrix()


def test_json_reader_failure_modes():
    with pytest.raises(KeyError):
        json_read(JSON_VERSIONS["v3"], json_write(JSON_VERSIONS["v1"], FULL))
    assert 2**53 + 1 != float(2**53 + 1)


# ---- exercise solutions
def test_varint_size_and_base64_and_json_integers():
    assert varint_size(1337) == 2 and varint_size(127) == 1 and varint_size(128) == 2
    assert len(varint_encode(zigzag(-1))) == 1
    import base64
    for n in [0, 1, 2, 3, 100, 1000]:
        assert base64_size(n) == len(base64.b64encode(bytes(n)))
    assert safe_json_integer(2**53) and not safe_json_integer(2**53 + 1) and safe_json_integer(-5)


def test_classify_change():
    v = AVRO_VERSIONS
    assert classify_change(v["v1"], v["v2"]) == "full"
    assert classify_change(v["v2"], v["v3"]) == "forward"
    assert classify_change(v["v3"], v["v4"]) == "backward"
    assert classify_change(v["v1"], {"name": "P", "fields": [{"name": "userName", "type": "long"}]}) == "none"


def test_pb_field_number_problems():
    old = PB_VERSIONS["v2"]
    reused = [PField("userName", 1, "string"), PField("age", 2, "int"), PField("interests", 3, "strings")]
    assert pb_field_number_problems(old, reused) == ["number 2 was favoriteNumber:int, now age:int"]
    assert pb_field_number_problems(old, PB_VERSIONS["v4"]) == []
    assert pb_field_number_problems(PB_VERSIONS["v2"], PB_VERSIONS["v3"]) == ["new field email is required: old data cannot supply it"]
    # and the bug is real: the old bytes decode without error as the new meaning
    assert pb_decode(reused, pb_encode(old, PERSON))["age"] == 1337


def test_rolling_upgrade_failures():
    v = AVRO_VERSIONS
    assert rolling_upgrade_failures(v["v1"], v["v2"], 3, 10, 2000) == 0
    n, u, m = 10, 3, 20_000
    failures = rolling_upgrade_failures(v["v2"], v["v3"], u, n, m)
    expected = m * ((n - u) / n) * (u / n)
    assert failures == pytest.approx(expected, rel=0.1)
    assert rolling_upgrade_failures(v["v2"], v["v3"], 0, n, 500) == 0 == rolling_upgrade_failures(v["v2"], v["v3"], n, n, 500)


# ---------- services with API versions, and actors
def test_service_safety_matrix_matches_actual_calls():
    from services_actors import API, call, safe_calls
    matrix = safe_calls()
    request = {"text": "free credits", "threshold": 0.2, "tenant": "t1"}
    for (c, s), verdict in matrix.items():
        try:
            call(c, s, request)
            worked = True
        except ValueError:
            worked = False
        assert worked == (verdict == "ok"), (c, s, verdict)
    assert matrix[("v1", "v2")] == matrix[("v2", "v1")] == "ok"
    assert matrix[("v2", "v3")] != "ok" and "tenant" in matrix[("v2", "v3")] and "label" in matrix[("v2", "v3")]
    assert set(API) == {"v1", "v2", "v3"}


def test_old_client_new_server_and_new_client_old_server():
    from services_actors import call
    assert call("v1", "v2", {"text": "free tickets"}) == {"label": "spam"}
    new_to_old = call("v2", "v1", {"text": "free tickets", "threshold": 0.99})
    assert new_to_old == {"label": "spam", "score": 0.0}          # old server: no score, default filled in
    assert call("v2", "v2", {"text": "hello", "threshold": 0.05})["label"] == "spam"   # threshold honoured by v2
    assert call("v2", "v2", {"text": "hello"})["label"] == "ok"                          # default threshold 0.5
    assert call("v3", "v3", {"text": "free", "tenant": "t"}) == {"score": 0.9}


def test_classify_directions():
    from services_actors import API, classify
    assert classify(API["v1"].request, API["v2"].request) == "full"
    assert classify(API["v2"].request, API["v3"].request) == "forward"
    assert classify(API["v2"].response, API["v3"].response) == "backward"
    assert classify(API["v1"].request, API["v1"].request) == "full"


def test_pick_version_precedence():
    from services_actors import pick_version
    keys = {"k": "v2"}
    assert pick_version("/v3/x", {"Accept": "a.v2+json"}, keys, "k") == "v3"
    assert pick_version("/x", {"Accept": "application/vnd.ml.v2+json"}, keys, "k") == "v2"
    assert pick_version("/x", {}, {"k": "v3"}, "k") == "v3"
    assert pick_version("/x", {}, {}, "unknown") == "v1"


def _chain(keep):
    from services_actors import RATING_V1, RATING_V2, Actor, ActorSystem, clamp_handler, sum_handler
    s = ActorSystem()
    s.add(Actor("validator", RATING_V1, clamp_handler, forward_to="sink", keep_unknown=keep))
    s.add(Actor("sink", RATING_V2, sum_handler))
    return s


def test_actor_preserves_unknown_fields_only_when_asked():
    from services_actors import RATING_V2
    events = [{"user": f"u{i}", "item": "m", "rating": r, "device": d}
              for i, (r, d) in enumerate([(9, "phone"), (3, "web"), (0, "phone")])]
    for keep, devices in ((True, {"phone": 2, "web": 1}), (False, {"unknown": 3})):
        s = _chain(keep)
        for e in events:
            s.send("validator", RATING_V2, e)
        s.run()
        assert s.actors["sink"].state == {"total": {"m": 5 + 3 + 1}, "devices": devices}
        assert s.actors["validator"].state["seen"] == 3 and not any(a.mailbox for a in s.actors.values())


def test_actor_final_state_same_for_every_interleaving_of_independent_chains():
    import json
    from services_actors import RATING_V1, RATING_V2, Actor, ActorSystem, clamp_handler, sum_handler
    outcomes = set()
    for seed in range(40):
        s = ActorSystem()
        for c in "ab":
            s.add(Actor("v" + c, RATING_V1, clamp_handler, forward_to="s" + c))
            s.add(Actor("s" + c, RATING_V2, sum_handler))
        for i in range(6):
            s.send("va", RATING_V2, {"user": "u", "item": f"i{i % 2}", "rating": i, "device": "d"})
            s.send("vb", RATING_V1, {"user": "u", "item": f"i{i % 3}", "rating": 10 - i})
        s.run(seed=seed)
        outcomes.add(json.dumps({n: a.state for n, a in s.actors.items() if n[0] == "s"}, sort_keys=True))
    assert len(outcomes) == 1


def test_order_sensitive_sink_differs_between_schedules():
    from services_actors import RATING_V1, RATING_V2, Actor, ActorSystem, clamp_handler, last_handler
    seen = set()
    for seed in range(30):
        s = ActorSystem()
        for n in ("p1", "p2"):
            s.add(Actor(n, RATING_V1, clamp_handler, forward_to="sink"))
        s.add(Actor("sink", RATING_V2, last_handler))
        s.send("p1", RATING_V1, {"user": "a", "item": "m", "rating": 1})
        s.send("p2", RATING_V1, {"user": "b", "item": "m", "rating": 5})
        s.run(seed=seed)
        seen.add(s.actors["sink"].state["m"])
    assert seen == {1, 5}
