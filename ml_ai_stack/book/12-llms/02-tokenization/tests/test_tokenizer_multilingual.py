import pytest

from bpe_tokenizer import ByteBPE
from tokenizer_multilingual import (PARALLEL, cost_multiplier, latency_multiplier, token_ratio,
                                    tokens_per_char, tokens_per_word)


def test_cost_multiplier_equals_token_ratio():
    assert cost_multiplier(30, 10) == token_ratio(30, 10) == 3.0


def test_latency_multiplier_dilutes_toward_one():
    assert latency_multiplier(30, 10) == 3.0
    assert latency_multiplier(30, 10, prefill_share=0.5) == pytest.approx(2.0)
    assert latency_multiplier(10, 10, prefill_share=0.3) == pytest.approx(1.0)


def test_per_char_and_per_word():
    assert tokens_per_char(6, "abcd ef") == pytest.approx(6 / 7)
    assert tokens_per_word(6, "one two three") == 2.0
    assert tokens_per_word(6, "日本語") is None


def test_byte_only_tokenizer_cost_follows_utf8_length():
    tok = ByteBPE().train("a" * 50, vocab_size=256)  # no merges: one token per byte
    n = {k: len(tok.encode(v)) for k, v in PARALLEL.items()}
    assert n["Chinese"] == len(PARALLEL["Chinese"].encode("utf-8"))
    assert n["Russian"] > len(PARALLEL["Russian"])  # two bytes per Cyrillic letter
    assert cost_multiplier(n["Chinese"], n["English"]) == n["Chinese"] / n["English"]
