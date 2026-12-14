import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ngram_lm import CharNGram, MLPLanguageModel, eval_nll, make_windows, train_lm
from ngram_lm_solutions import InterpolatedNGram, best_k, bits_per_char, perplexity_from_probs

TEXT = (Path(__file__).parent.parent / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
TRAIN, VAL = TEXT[:40_000], TEXT[40_000:45_000]
VOCAB = sorted(set(TEXT))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("k", [0.01, 1.0])
def test_distribution_sums_to_one(n, k):
    m = CharNGram(n, k).fit(TRAIN, VOCAB)
    for h in ["", "th", "zzq", "the "]:
        d = m.distribution(h)
        assert d.sum() == pytest.approx(1.0)
        assert d[m.index["e"]] == pytest.approx(m.prob(h, "e"))


def test_add_k_formula_by_hand():
    m = CharNGram(2, k=1.0).fit("abababac", vocab=["a", "b", "c"])
    # after "a": b three times, c once
    assert m.prob("a", "b") == pytest.approx(4 / 7)
    assert m.prob("a", "c") == pytest.approx(2 / 7)
    assert m.prob("a", "a") == pytest.approx(1 / 7)


def test_uniform_model_has_perplexity_v():
    m = CharNGram(1, k=1.0).fit("", vocab=list("abcd"))
    assert m.perplexity("abcdab") == pytest.approx(4.0)


def test_mle_unseen_is_infinite_and_smoothing_fixes_it():
    vocab = ["a", "b", "c"]
    assert math.isinf(CharNGram(2, k=0.0).fit("ababab", vocab).perplexity("ac"))
    assert math.isfinite(CharNGram(2, k=0.5).fit("ababab", vocab).perplexity("ac"))


def test_train_perplexity_falls_with_n():
    ppl = [CharNGram(n, 0.01).fit(TRAIN, VOCAB).perplexity(TRAIN) for n in (1, 2, 3, 4)]
    assert all(a > b for a, b in zip(ppl, ppl[1:]))


def test_nll_matches_torch_cross_entropy():
    m = CharNGram(2, k=0.1).fit(TRAIN, VOCAB)
    text = VAL[:500]
    logp = torch.tensor(np.log(np.stack([m.distribution(text[i - 1] if i else "") for i in range(len(text))])))
    targets = torch.tensor([m.index[c] for c in text])
    assert m.nll(text) == pytest.approx(torch.nn.functional.nll_loss(logp, targets).item(), rel=1e-9)


def test_sample_is_deterministic_and_in_vocab():
    m = CharNGram(3, 0.01).fit(TRAIN, VOCAB)
    a, b = m.sample(50, seed=3), m.sample(50, seed=3)
    assert a == b and len(a) == 50 and set(a) <= set(VOCAB)


def test_make_windows():
    X, y = make_windows(torch.arange(10), 3)
    assert X.shape == (7, 3) and y.tolist() == list(range(3, 10))
    assert X[0].tolist() == [0, 1, 2]


def test_mlp_loss_starts_near_ln_v_and_falls():
    stoi = {c: i for i, c in enumerate(VOCAB)}
    ids = torch.tensor([stoi[c] for c in TRAIN])
    X, y = make_windows(ids, 4)
    torch.manual_seed(0)
    mlp = MLPLanguageModel(len(VOCAB), 4, 16, 64)
    start = eval_nll(mlp, X, y)
    assert abs(start - math.log(len(VOCAB))) < 0.3
    train_lm(mlp, X, y, steps=300, batch=128)
    assert eval_nll(mlp, X, y) < start - 1.0


def test_perplexity_from_probs():
    assert perplexity_from_probs([4 / 7]) == pytest.approx(1.75)
    assert perplexity_from_probs([0.25] * 8) == pytest.approx(4.0)
    assert math.isinf(perplexity_from_probs([0.5, 0.0]))


def test_best_k_picks_minimum():
    k, ppl = best_k(TRAIN, VAL, 3, [1.0, 0.1, 0.01], VOCAB)
    for other in (1.0, 0.1, 0.01):
        assert ppl <= CharNGram(3, other).fit(TRAIN, VOCAB).perplexity(VAL) + 1e-12
    assert k in (1.0, 0.1, 0.01)


def test_interpolation_is_distribution_and_beats_single_order():
    lam = [0.05, 0.15, 0.4, 0.4]
    mix = InterpolatedNGram(lam).fit(TRAIN, VOCAB)
    assert sum(mix.prob("th", c) for c in VOCAB) == pytest.approx(1.0)
    best_single = min(CharNGram(n, 0.01).fit(TRAIN, VOCAB).perplexity(VAL) for n in (1, 2, 3, 4))
    assert mix.perplexity(VAL) < best_single
    with pytest.raises(ValueError):
        InterpolatedNGram([0.5, 0.6])


def test_bits_per_char():
    a = bits_per_char(1.60, 30_000, 30_000)
    b = bits_per_char(4.9, 9_000, 30_000)
    assert a == pytest.approx(1.60 / math.log(2))
    assert b == pytest.approx(4.9 * 9000 / 30000 / math.log(2))
    assert b < a  # model B is better per character


def test_exercise4_weights_beat_best_4gram_on_chapter_split():
    split = int(0.9 * len(TEXT))
    train, val = TEXT[:split], TEXT[split:]
    mix = InterpolatedNGram([0.01, 0.04, 0.15, 0.4, 0.4]).fit(train, VOCAB)
    ppl = mix.perplexity(val)
    assert ppl < 5.22
    assert ppl == pytest.approx(4.69, abs=0.01)
