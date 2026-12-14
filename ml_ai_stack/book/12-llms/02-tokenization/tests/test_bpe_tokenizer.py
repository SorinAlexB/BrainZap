import random
from pathlib import Path

import pytest

from bpe_tokenizer import ByteBPE, merge, pretokenize
from bpe_tokenizer_solutions import StreamingDecoder, naive_encode, sliding_windows, train_merges_strings

TEXT = (Path(__file__).parent.parent.parent / "01-language-modeling" / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tok():
    return ByteBPE().train(TEXT[:60_000], vocab_size=600, special_tokens=["<|endoftext|>"])


def random_unicode(rng, n):
    pools = ["abcdefghij ,.!?'\n", "äöüéèñç", "日本語中文", "🦊🙂", "\t  0123456789"]
    return "".join(rng.choice(rng.choice(pools)) for _ in range(n))


def test_pretokenize_covers_text():
    rng = random.Random(0)
    for _ in range(200):
        s = random_unicode(rng, rng.randint(0, 40))
        assert "".join(pretokenize(s)) == s


def test_merge_non_overlapping():
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1]
    assert merge([1, 2, 3, 1, 2], (1, 2), 7) == [7, 3, 7]
    assert merge([], (1, 2), 7) == []


def test_vocab_size_and_ids(tok):
    assert tok.vocab_size == 600
    assert len(tok.merges) == 600 - 256 - 1
    assert tok.special["<|endoftext|>"] == 599
    for pair, new_id in tok.merges.items():
        assert tok.vocab[new_id] == tok.vocab[pair[0]] + tok.vocab[pair[1]]
        assert pair[0] < new_id and pair[1] < new_id  # built only from earlier tokens


def test_round_trip_random_unicode(tok):
    rng = random.Random(1)
    for _ in range(300):
        s = random_unicode(rng, rng.randint(0, 60))
        assert tok.decode(tok.encode(s)) == s


def test_round_trip_training_text_and_compression(tok):
    part = TEXT[60_000:70_000]
    ids = tok.encode(part)
    assert tok.decode(ids) == part
    assert len(ids) < 0.7 * len(part.encode("utf-8"))


def test_ids_in_range(tok):
    ids = tok.encode("Hello 🦊 world<|endoftext|>")
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_special_tokens(tok):
    s = "a<|endoftext|>b"
    assert tok.special["<|endoftext|>"] in tok.encode(s)
    assert tok.special["<|endoftext|>"] not in tok.encode(s, allow_special=False)
    assert tok.decode(tok.encode(s, allow_special=False)) == s


def test_training_is_deterministic():
    a = ByteBPE().train(TEXT[:20_000], 320)
    b = ByteBPE().train(TEXT[:20_000], 320)
    assert a.merges == b.merges


def test_first_merge_is_most_frequent_pair():
    t = ByteBPE().train("ab ab ab cd", 257)
    # " a" occurs twice, "ab" three times: (97, 98) must win
    assert list(t.merges)[0] == (97, 98)


def test_train_merges_strings_by_hand():
    assert train_merges_strings({"cat": 4, "cats": 3, "hat": 5}, 2) == ["at", "cat"]


def test_naive_encode_matches_rank_encode(tok):
    rng = random.Random(2)
    chunks = pretokenize(TEXT[80_000:90_000]) + [random_unicode(rng, 8) for _ in range(50)]
    for c in chunks:
        assert naive_encode(tok, c) == tok._encode_chunk(c)


def test_sliding_windows():
    X, Y = sliding_windows(list(range(10)), context=4, stride=4)
    assert X.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert Y.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    X1, _ = sliding_windows(list(range(10)), context=4, stride=1)
    assert X1.shape == (6, 4)


def test_streaming_decoder(tok):
    s = "naïve café 🦊 日本"
    dec = StreamingDecoder(tok)
    pieces = [dec.push(i) for i in tok.encode(s)] + [dec.flush()]
    assert "".join(pieces) == s
    assert all("�" not in p for p in pieces)
