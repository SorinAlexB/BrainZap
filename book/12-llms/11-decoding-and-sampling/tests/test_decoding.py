import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import special, stats

from decoding import (beam_search, frequency_presence_penalty, greedy_decode, min_p_filter,
                      repetition_penalty, sample_next, sequence_logprob, softmax, top_k_filter,
                      top_p_filter)
from decode_gpt import CharTokenizer, GPTConfig, TinyGPT, train_lm
from decoding_solutions import (entropy_at_temperature, epsilon_filter, exhaustive_best,
                                no_repeat_ngram_filter)

torch.set_num_threads(1)
RNG = np.random.default_rng(123)


def random_logits(n=8):
    return RNG.normal(size=n) * 2


@pytest.mark.parametrize("T", [0.3, 1.0, 2.5])
def test_softmax_matches_scipy(T):
    z = random_logits()
    np.testing.assert_allclose(softmax(z, T), special.softmax(z / T), atol=1e-12)


def test_temperature_limits():
    z = np.array([1.0, 3.0, 2.0])
    assert softmax(z, 1e-3)[1] == pytest.approx(1.0)
    np.testing.assert_allclose(softmax(z, 1e6), np.ones(3) / 3, atol=1e-5)
    with pytest.raises(ValueError):
        softmax(z, 0)


def test_top_k_renormalises_the_k_largest():
    z = random_logits(10)
    p = softmax(top_k_filter(z, 3))
    top = np.argsort(-z)[:3]
    assert set(np.nonzero(p)[0]) == set(top)
    full = softmax(z)
    np.testing.assert_allclose(p[top], full[top] / full[top].sum())


def test_top_p_is_smallest_set_reaching_p_brute_force():
    for _ in range(50):
        z = random_logits(6)
        probs = softmax(z)
        for p in (0.3, 0.5, 0.8, 0.95, 1.0):
            kept = set(np.nonzero(np.isfinite(top_p_filter(z, p)))[0])
            # brute force: smallest subset with mass >= p (ties impossible with random floats)
            best = None
            for size in range(1, 7):
                for subset in itertools.combinations(range(6), size):
                    if probs[list(subset)].sum() >= p - 1e-12:
                        best = set(subset) if best is None or probs[list(subset)].sum() > probs[list(best)].sum() else best
                if best is not None:
                    break
            assert kept == best


def test_min_p_threshold():
    z = np.log(np.array([0.5, 0.2, 0.15, 0.1, 0.05]))
    kept = np.isfinite(min_p_filter(z, 0.3))
    assert kept.tolist() == [True, True, True, False, False]  # threshold 0.15


@pytest.mark.parametrize("kw", [dict(), dict(temperature=0.6), dict(top_k=3),
                                dict(top_p=0.7), dict(min_p=0.2), dict(temperature=1.5, top_p=0.9)])
def test_sampling_frequencies_match_formula(kw):
    z = np.array([1.2, 0.8, 0.1, -0.3, -1.0, -2.0])
    rng = np.random.default_rng(0)
    n = 40_000
    counts = np.bincount([sample_next(z, rng, **kw) for _ in range(n)], minlength=len(z))
    zz = z / kw.get("temperature", 1.0)
    if "top_k" in kw:
        zz = top_k_filter(zz, kw["top_k"])
    if "top_p" in kw:
        zz = top_p_filter(zz, kw["top_p"])
    if "min_p" in kw:
        zz = min_p_filter(zz, kw["min_p"])
    expected = softmax(zz)
    assert counts[expected == 0].sum() == 0
    support = expected > 0
    assert stats.chisquare(counts[support], expected[support] * n).pvalue > 1e-3


def test_penalties_lower_seen_tokens_only():
    z = np.array([2.0, -1.0, 0.5])
    out = repetition_penalty(z, [0, 1, 1], 1.3)
    assert out[0] < z[0] and out[1] < z[1] and out[2] == z[2]
    assert softmax(out)[2] > softmax(z)[2]
    fp = frequency_presence_penalty(z, [1, 1, 1], frequency=0.2, presence=0.5)
    assert fp[1] == pytest.approx(-1.0 - 0.6 - 0.5) and fp[0] == 2.0


def markov_step(table):
    def step(seq):
        return table[seq[-1]]
    return step


def test_beam_search_matches_exhaustive_and_beats_greedy():
    rng = np.random.default_rng(5)
    V = 4
    for _ in range(20):
        table = np.log(rng.dirichlet(np.ones(V) * 0.5, size=V))
        step = markov_step(table)
        best, best_lp = exhaustive_best(step, [0], 4, V)
        seq, lp = beam_search(step, [0], 4, beam_width=V ** 3)
        assert seq == best and lp == pytest.approx(best_lp)
        g = greedy_decode(step, [0], 4)
        assert sequence_logprob(step, [0], g[1:]) <= best_lp + 1e-12
        b2, lp2 = beam_search(step, [0], 4, beam_width=2)
        assert lp2 == pytest.approx(sequence_logprob(step, [0], b2[1:]))


def test_beam_search_eos_and_length_penalty():
    # token 2 is EOS. Ending right away has logp log(0.4); continuing costs more in total.
    def step(seq):
        return np.log(np.array([0.3, 0.3, 0.4]))
    seq, lp = beam_search(step, [0], 3, beam_width=2, eos=2)
    assert seq == [0, 2] and lp == pytest.approx(np.log(0.4))


def test_tiny_gpt_learns_and_greedy_is_deterministic():
    text = Path(__file__).parents[2].joinpath("01-language-modeling/data/tinyshakespeare.txt").read_text()[:20000]
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text))
    torch.manual_seed(0)
    m = TinyGPT(GPTConfig(tok.vocab_size, block_size=32, n_layer=1, d_model=32))
    losses = train_lm(m, data, steps=60, batch_size=16)
    assert np.mean(losses[-10:]) < np.mean(losses[:5]) - 0.5

    def step(seq):
        return torch.log_softmax(m.next_logits(torch.tensor([seq])), -1)[0].numpy()
    p = tok.encode("The ")
    assert greedy_decode(step, p, 20) == greedy_decode(step, p, 20)
    assert np.exp(step(p)).sum() == pytest.approx(1.0, abs=1e-5)


def test_epsilon_filter():
    z = np.log(np.array([0.6, 0.3, 0.06, 0.04]))
    assert np.isfinite(epsilon_filter(z, 0.05)).tolist() == [True, True, True, False]
    assert np.isfinite(epsilon_filter(z, 0.9)).tolist() == [True, False, False, False]


def test_entropy_increases_with_temperature():
    z = random_logits(12)
    hs = [entropy_at_temperature(z, T) for T in (0.1, 0.5, 1, 2, 5, 100)]
    assert all(a < b for a, b in zip(hs, hs[1:]))
    assert hs[-1] == pytest.approx(np.log(12), abs=0.01)


def test_exhaustive_on_toy_table():
    A, B, X, Y, W = range(5)
    table = {(): [0.6, 0.4, 0, 0, 0], (A,): [0, 0, 0.34, 0.33, 0.33], (B,): [0, 0, 0.9, 0.05, 0.05]}

    def step(seq):
        with np.errstate(divide="ignore"):
            return np.log(np.array(table.get(tuple(seq), [0.2] * 5)))
    best, lp = exhaustive_best(step, [], 2, 5)
    assert best == [B, X] and np.exp(lp) == pytest.approx(0.36)


def test_no_repeat_ngram():
    seq = [1, 2, 3, 1, 2]
    out = no_repeat_ngram_filter(np.zeros(5), seq, 3)   # (1, 2) was followed by 3
    assert np.isinf(out).tolist() == [False, False, False, True, False]
    assert np.isinf(no_repeat_ngram_filter(np.zeros(5), seq, 1)).sum() == 3  # 1, 2, 3 all seen
