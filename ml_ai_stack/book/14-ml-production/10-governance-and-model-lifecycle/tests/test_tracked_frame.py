import pandas as pd
import pytest

from tracked_frame import TrackedFrame


def build():
    raw = pd.DataFrame({"email": ["a@x.com", "b@y.org"], "price": [10.0, 20.0], "usage": [5, 4], "last_login": [3, 10]})
    tf = TrackedFrame(raw)
    tf.derive("domain", ["email"], "after_at", lambda e: e.str.split("@").str[1])
    tf.derive("price_per_use", ["price", "usage"], "divide", lambda p, u: p / u)
    tf.derive("risk", ["price_per_use", "last_login"], "weighted_sum", lambda a, b: a + 0.1 * b)
    return tf


def test_backward_query_returns_raw_columns_through_a_chain():
    tf = build()
    assert tf.depends_on("risk") == {"price", "usage", "last_login"}
    assert tf.depends_on("domain") == {"email"} and tf.depends_on("price") == {"price"}


def test_forward_query_finds_direct_and_indirect_users():
    tf = build()
    assert tf.used_by("price") == {"price_per_use", "risk"}
    assert tf.used_by("email") == {"domain"} and tf.used_by("risk") == set()


def test_values_are_computed_and_original_frame_is_untouched():
    raw = pd.DataFrame({"price": [10.0], "usage": [5]})
    tf = TrackedFrame(raw).derive("ppu", ["price", "usage"], "divide", lambda p, u: p / u)
    assert tf.df["ppu"].iloc[0] == 2.0 and "ppu" not in raw.columns


def test_unknown_source_and_overwrite_are_refused():
    tf = build()
    with pytest.raises(KeyError):
        tf.derive("z", ["nope"], "x", lambda s: s)
    with pytest.raises(ValueError):
        tf.derive("risk", ["price"], "x", lambda s: s)
    with pytest.raises(KeyError):
        tf.depends_on("ghost")


def test_explain_text():
    tf = build()
    assert tf.explain("risk") == "risk = weighted_sum(price_per_use, last_login)" and tf.explain("email") == "email (raw)"
