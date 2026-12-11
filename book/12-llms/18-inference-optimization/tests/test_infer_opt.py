import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from infer_opt import (CachedGPT, GPTConfig, acceptance_rate, bigram_probs, dequantize,
                       expected_tokens_per_step, gpt_target_fn, greedy_no_cache, greedy_with_cache,
                       kv_cache_bytes, quantize_model, quantize_symmetric, speculative_generate,
                       speculative_step, verify_token)
from infer_opt_solutions import (best_gamma, dequantize_asymmetric, emitted_distribution, max_batch,
                                 quantize_asymmetric, speedup, nf4_block_sweep)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = CachedGPT(GPTConfig(vocab_size=11, context_length=24, d_model=32, n_heads=4, n_layers=2))
    with torch.no_grad():                       # larger weights than the init, so logits are not flat
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.3)
    return m.eval()


def test_cache_gives_same_logits_as_full_pass(model):
    seq = torch.randint(0, 11, (3, 24), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        full, _ = model(seq)
        logits, cache = model(seq[:, :5])
        parts = [logits]
        for t in range(5, 24):
            logits, cache = model(seq[:, t:t + 1], cache)
            parts.append(logits)
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-5, rtol=1e-5)
    assert cache[0][0].shape == (3, 4, 24, 8)


def test_cache_chunked_prefill(model):
    """Feeding several new tokens at once on top of a cache also matches."""
    seq = torch.randint(0, 11, (1, 20), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        full, _ = model(seq)
        a, cache = model(seq[:, :8])
        b, _ = model(seq[:, 8:], cache)
    torch.testing.assert_close(torch.cat([a, b], 1), full, atol=1e-5, rtol=1e-5)


def test_cache_respects_context_length(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, 25, dtype=torch.long))


def test_greedy_same_tokens_and_work_counts(model):
    prompt = [1, 2, 3]
    a, work_a = greedy_no_cache(model, prompt, 10)
    b, work_b = greedy_with_cache(model, prompt, 10)
    assert a == b and len(a) == 13
    assert work_a == sum(range(3, 13))
    assert work_b == 3 + 9


def test_kv_cache_bytes_llama2_7b():
    assert kv_cache_bytes(32, 32, 128, 1) == 512 * 1024
    assert kv_cache_bytes(32, 32, 128, 4096, batch=8) == 16 * 2 ** 30


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("per_channel", [True, False])
def test_quantization_error_bound(bits, per_channel):
    w = torch.randn(16, 40, generator=torch.Generator().manual_seed(3))
    codes, scale = quantize_symmetric(w, bits, per_channel)
    qmax = 2 ** (bits - 1) - 1
    assert codes.dtype == torch.int8 and codes.abs().max() <= qmax
    err = (dequantize(codes, scale) - w).abs()
    assert torch.all(err <= scale / 2 + 1e-7)
    # the largest weight of each group is represented exactly (code ±qmax)
    assert codes.abs().amax().item() == qmax


def test_quantization_matches_torch_fake_quantize():
    w = torch.randn(8, 30, generator=torch.Generator().manual_seed(4))
    codes, scale = quantize_symmetric(w, 8, True)
    ref = torch.fake_quantize_per_channel_affine(w, scale.flatten(), torch.zeros(8, dtype=torch.int32),
                                                 0, -127, 127)
    torch.testing.assert_close(dequantize(codes, scale), ref)


def test_quantize_model_bytes_and_closeness(model):
    q8, nbytes = quantize_model(model, 8, True)
    n2d = sum(p.numel() for p in model.parameters() if p.dim() == 2)
    rows = sum(p.shape[0] for p in model.parameters() if p.dim() == 2)
    n1d = sum(p.numel() for p in model.parameters() if p.dim() == 1)
    assert nbytes == n2d + 4 * rows + 4 * n1d
    x = torch.randint(0, 11, (2, 24), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        p_ref = torch.softmax(model(x)[0], -1)
        p_q = torch.softmax(q8(x)[0], -1)
    assert (p_ref - p_q).abs().max() < 0.06      # int8 error stays small next to probabilities up to ~0.3
    assert torch.argmax(p_ref, -1).eq(torch.argmax(p_q, -1)).float().mean() > 0.8
    # the original model is untouched
    assert not any(torch.equal(a, b) for a, b in zip(model.parameters(), q8.parameters()) if a.dim() == 2)


def test_acceptance_rate_is_one_minus_tv():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p, q = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))
        assert acceptance_rate(p, q) == pytest.approx(1 - 0.5 * np.abs(p - q).sum())
    assert acceptance_rate(p, p) == pytest.approx(1.0)


def test_verify_token_output_follows_target_chi_square():
    from scipy import stats
    p = np.array([0.5, 0.3, 0.15, 0.05])
    q = np.array([0.1, 0.2, 0.3, 0.4])
    rng = np.random.default_rng(1)
    toks = [verify_token(p, q, int(rng.choice(4, p=q)), rng)[1] for _ in range(40_000)]
    counts = np.bincount(toks, minlength=4)
    assert stats.chisquare(counts, p * len(toks)).pvalue > 0.001


def test_speculative_markov_chain_sequence_distribution():
    """For a Markov-chain target and draft, the distribution of 3-token continuations equals the target's."""
    rng = np.random.default_rng(2)
    V = 3
    P = rng.dirichlet(np.ones(V), size=V)
    Q = rng.dirichlet(np.ones(V) * 0.5, size=V)
    gamma = 2
    target_fn = lambda seq: np.stack([P[t] for t in seq[-(gamma + 1):]])
    draft_fn = lambda seq: Q[seq[-1]]
    counts = np.zeros((V, V, V))
    n = 30_000
    for _ in range(n):
        seq, _ = speculative_generate(target_fn, draft_fn, [0], 3, gamma, rng)
        counts[tuple(seq[1:])] += 1
    exact = np.einsum("a,ab,bc->abc", P[0], P, P)
    from scipy import stats
    assert stats.chisquare(counts.ravel(), exact.ravel() * n).pvalue > 0.001


def test_tokens_per_step_formula():
    p = np.array([0.6, 0.3, 0.1])
    q = np.array([0.2, 0.5, 0.3])
    alpha = acceptance_rate(p, q)
    gamma = 3
    rng = np.random.default_rng(3)
    lens = [len(speculative_step(lambda s: np.tile(p, (gamma + 1, 1)), lambda s: q, [], gamma, rng))
            for _ in range(20_000)]
    assert np.mean(lens) == pytest.approx(expected_tokens_per_step(alpha, gamma), abs=0.03)
    assert expected_tokens_per_step(1.0, 4) == 5
    assert expected_tokens_per_step(0.0, 4) == 1


def test_greedy_speculative_equals_greedy(model):
    """With one-hot (greedy) target and draft, the output is exactly the target's greedy text."""
    gamma = 3
    soft = gpt_target_fn(model, gamma)
    hard_target = lambda seq: np.eye(11)[soft(seq).argmax(1)]
    draft_table = np.eye(11)[np.random.default_rng(4).integers(0, 11, 11)]   # a poor, deterministic draft
    out, calls = speculative_generate(hard_target, lambda s: draft_table[s[-1]], [1, 2, 3], 15, gamma,
                                      np.random.default_rng(5))
    ref, _ = greedy_with_cache(model, [1, 2, 3], 15)
    assert out == ref
    assert calls <= 15


def test_bigram_probs_rows_sum_to_one():
    B = bigram_probs([0, 1, 1, 2, 0, 1], 3, alpha=0.0)
    np.testing.assert_allclose(B.sum(1), 1)
    assert B[0, 1] == 1.0 and B[1, 1] == 0.5


# ---------------------------------------------------------------- exercise solutions

def test_ex1_max_batch():
    assert kv_cache_bytes(40, 8, 128, 1) == 163_840
    assert max_batch(50e9, 40, 8, 128, 8192) == 37
    assert max_batch(50e9, 40, 40, 128, 8192) == 7


def test_ex2_by_hand():
    p, q = np.array([0.6, 0.3, 0.1]), np.array([0.3, 0.3, 0.4])
    assert acceptance_rate(p, q) == pytest.approx(0.7)
    assert expected_tokens_per_step(0.7, 2) == pytest.approx(2.19)


def test_ex3_asymmetric_beats_symmetric_on_positive_data():
    x = torch.rand(1000, generator=torch.Generator().manual_seed(0))
    codes, scale, zp = quantize_asymmetric(x, 8)
    assert codes.min() >= 0 and codes.max() <= 255
    err_a = (dequantize_asymmetric(codes, scale, zp) - x).abs().max()
    c2, s2 = quantize_symmetric(x[None], 8, per_channel=False)
    err_s = (dequantize(c2, s2)[0] - x).abs().max()
    assert err_a < 0.6 * err_s
    assert err_a <= scale / 2 + 1e-7


def test_ex4_best_gamma():
    assert speedup(0.8, 1, 0.0) == pytest.approx(1.8)
    g, s = best_gamma(0.8, 0.05)
    assert g == 8 and s == pytest.approx(3.092, abs=1e-3)
    g, s = best_gamma(0.6, 0.2)
    assert g == 2 and s == pytest.approx(1.4)


def test_ex5_wrong_residual_is_biased():
    rng = np.random.default_rng(6)
    for _ in range(10):
        p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
        np.testing.assert_allclose(emitted_distribution(p, q, "correct"), p, atol=1e-12)
        alpha = acceptance_rate(p, q)
        np.testing.assert_allclose(emitted_distribution(p, q, "target"), np.minimum(p, q) + (1 - alpha) * p,
                                   atol=1e-12)
    p, q = np.array([0.6, 0.3, 0.1]), np.array([0.3, 0.3, 0.4])
    np.testing.assert_allclose(emitted_distribution(p, q, "target"), [0.48, 0.39, 0.13])


def test_nf4_block_sweep_error_falls_and_bits_rise():
    torch.manual_seed(0)
    w = torch.distributions.StudentT(3.0).sample((256, 256))
    res = nf4_block_sweep(w, [256, 64, 16])
    assert res[0][0] > res[1][0] > res[2][0]
    assert res[0][1] < res[1][1] < res[2][1]
