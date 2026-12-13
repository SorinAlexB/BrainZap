from pathlib import Path

import pytest

from bpe_tokenizer import ByteBPE
from tokenizer_variants import (LossyWordPiece, code_pretokenize, digit_pretokenize, synthetic_code,
                                tokens_per_segment, train_variants)

TEXT = (Path(__file__).parent.parent.parent / "01-language-modeling" / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
TRAIN = TEXT[:40_000] + "\n\n" + synthetic_code(120)


@pytest.fixture(scope="module")
def variants():
    return train_variants(TRAIN, 700, ["<|endoftext|>"])


def test_pretokenizers_cover_text():
    s = "def f(x):\n\tif x:\n    return 12.0*50=600  \n\n"
    assert "".join(code_pretokenize(s)) == s
    assert "".join(digit_pretokenize(s)) == s


def test_digit_pretokenizer_splits_every_digit():
    assert [c for c in digit_pretokenize("a 870") if c.isdigit()] == ["8", "7", "0"]


def test_code_aware_keeps_four_spaces_as_one_id(variants):
    ids = variants["code-aware"].encode("    ")
    assert len(ids) == 1
    assert variants["code-aware"].vocab[ids[0]] == b"    "


def test_digit_variant_gives_equal_counts_for_neighbouring_numbers(variants):
    t = variants["digits"]
    assert len(t.encode("870")) == len(t.encode("871")) == 3
    assert len(t.encode("1000")) == len(t.encode("1001")) == 4


def test_bpe_variants_round_trip(variants):
    probe = "Hello 🦊 日本語\ndef f(x):\n\tif x:\n    return 12.0*50=600"
    for t in variants.values():
        assert t.decode(t.encode(probe)) == probe


def test_wordpiece_maps_emoji_and_cjk_to_unk_and_lowercases():
    wp = LossyWordPiece(TRAIN)
    toks = wp.tokenize("The 🦊 日本 THE")
    assert toks.count("[UNK]") == 3
    assert toks[0] == toks[-1] == "the"
    assert wp.tokenize("a\n\nb") == wp.tokenize("a b")  # newlines and spacing are gone


def test_tokens_per_segment_shape(variants):
    out = tokens_per_segment({**variants, "wp": LossyWordPiece(TRAIN)}, ["abc", "日本"])
    assert set(out) == {"baseline", "code-aware", "digits", "wp"}
    assert all(len(v) == 2 for v in out.values())


def test_default_pretokenizer_unchanged():
    assert ByteBPE().pretokenizer("a b") == ["a", " b"]
