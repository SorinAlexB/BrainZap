import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from interp_solutions import (component_shares, mean_ablate_accuracy,
                              patch_head_noising, sae_splice_loss, train_topk_sae)
from mechinterp import (N_KEYS, N_PAIRS, SEQ_LEN, TinyTransformer,
                        ablate_head_accuracy, accuracy, attention_on_matching_value,
                        direct_logit_attribution, logit_diff, logit_lens, make_batch,
                        ov_copy_score, patch_head, probe_features, qk_match_matrix,
                        swap_two_keys, train_model)
from sklearn.linear_model import LogisticRegression
from superposition import (feature_recovery, keep_top_features_loss, reconstruction_loss,
                           represented_features, sparse_features, train_sae, train_toy)


@pytest.fixture(scope="module")
def model():
    return train_model(steps=1000, seed=0)


@pytest.fixture(scope="module")
def prompts():
    rng = np.random.default_rng(7)
    tokens, answers = make_batch(rng, 1000)
    corrupt, ca, cb = swap_two_keys(tokens, rng)
    keep = ca != cb
    return tokens, answers, tokens[keep], corrupt[keep], ca[keep], cb[keep]


@pytest.fixture(scope="module")
def toy():
    return train_toy(20, 5, 0.97)


@pytest.fixture(scope="module")
def toy_acts(toy):
    x = sparse_features(np.random.default_rng(1), 100_000, 20, 0.97)
    with torch.no_grad():
        return toy.hidden(x)


def test_batch_structure():
    tokens, answers = make_batch(np.random.default_rng(0), 200)
    assert tokens.shape == (200, SEQ_LEN)
    for row, ans in zip(tokens, answers):
        keys, values = row[0:6:2], row[1:6:2]
        assert len(set(keys.tolist())) == N_PAIRS
        assert (keys < N_KEYS).all() and (values >= N_KEYS).all()
        assert ans == values[(keys == row[-1]).nonzero()[0, 0]]


def test_model_solves_task(model):
    assert accuracy(model) > 0.99


def test_residual_stream_is_exact_sum_of_components(model, prompts):
    tokens = prompts[0][:50]
    cache: dict = {}
    logits = model(tokens, cache=cache)
    total = model.W_E[tokens] + model.W_pos[:SEQ_LEN]
    for l in range(model.n_layers):
        total = total + cache[f"head_out.{l}"].sum(dim=2)
    torch.testing.assert_close(total, cache["resid_final"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cache["resid_final"] @ model.W_U, logits, atol=1e-5, rtol=1e-5)


def test_direct_logit_attribution_sums_to_logit_difference(model, prompts):
    _, _, tk, _, ca, cb = prompts
    dla = direct_logit_attribution(model, tk, ca, cb)
    with torch.no_grad():
        expected = float(logit_diff(model(tk), ca, cb).mean())
    assert sum(dla.values()) == pytest.approx(expected, rel=1e-4)
    shares = component_shares(dla)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["L1H0"] + shares["L1H1"] > 0.95


def test_attention_is_causal_and_normalised(model, prompts):
    cache: dict = {}
    with torch.no_grad():
        model(prompts[0][:20], cache=cache)
    for l in range(2):
        p = cache[f"pattern.{l}"]
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p.sum(-1)))
        assert torch.triu(p, diagonal=1).abs().max() == 0


def test_hand_written_head_matches_torch_attention(model, prompts):
    tokens = prompts[0][:10]
    cache: dict = {}
    with torch.no_grad():
        model(tokens, cache=cache)
        x = cache["resid_pre.0"]
        h = 0
        q, k, v = (x @ W[0][h] for W in (model.W_Q, model.W_K, model.W_V))
        z = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], is_causal=True)[:, 0]
        ours = cache["head_out.0"][:, :, h]
        torch.testing.assert_close(z @ model.W_O[0][h], ours, atol=1e-5, rtol=1e-5)


def test_circuit_reading_from_weights(model, prompts):
    tokens = prompts[0]
    for h in range(2):
        assert attention_on_matching_value(model, tokens, 1, h) > 0.9
        assert ov_copy_score(model, 1, h) > 1.0
        S = qk_match_matrix(model, 1, h)
        assert (S.argmax(dim=1) == torch.arange(N_KEYS)).float().mean() > 0.7
    # L0H0 attends from each value position to the key just before it
    cache: dict = {}
    with torch.no_grad():
        model(tokens, cache=cache)
    p = cache["pattern.0"][:, 0].mean(0)
    assert all(p[i, i - 1] > 0.8 for i in (1, 3, 5))


def test_logit_lens_only_works_at_the_end(model, prompts):
    _, _, tk, _, ca, _ = prompts
    stages = logit_lens(model, tk)
    accs = [(s.argmax(-1) == ca).float().mean().item() for s in stages]
    assert accs[0] < 0.3 and accs[1] < 0.5 and accs[2] > 0.99


def test_probe_finds_key_only_after_layer_zero(model):
    toks, _ = make_batch(np.random.default_rng(11), 3000)
    y = toks[:, 0].numpy()
    accs = {}
    for stage in ("resid_pre.0", "resid_pre.1"):
        X = probe_features(model, toks, stage, 1)
        clf = LogisticRegression(max_iter=2000).fit(X[:2000], y[:2000])
        accs[stage] = clf.score(X[2000:], y[2000:])
    assert accs["resid_pre.0"] < 0.25
    assert accs["resid_pre.1"] > 0.95


def test_swap_two_keys_gold_answers(prompts):
    tokens, _, tk, cr, ca, cb = prompts
    for t, c, a, b in zip(tk[:100], cr[:100], ca[:100], cb[:100]):
        assert a == t[(t[0:6:2] == t[-1]).nonzero()[0, 0] * 2 + 1]
        assert b == c[(c[0:6:2] == c[-1]).nonzero()[0, 0] * 2 + 1]


def test_activation_patching_localises_the_circuit(model, prompts):
    _, _, tk, cr, ca, cb = prompts
    last = SEQ_LEN - 1
    late = sum(patch_head(model, tk, cr, 1, h, last, ca, cb) for h in range(2))
    assert late > 0.9
    early = sum(patch_head(model, tk, cr, 0, 0, p, ca, cb) for p in (1, 3, 5))
    assert early > 0.8
    # a head at a position that never changed cannot matter
    assert abs(patch_head(model, tk, cr, 0, 0, last, ca, cb)) < 0.1
    # noising patch on the late heads destroys most of the behaviour
    assert sum(patch_head_noising(model, tk, cr, 1, h, last, ca, cb) for h in range(2)) > 0.9


def test_patching_everything_restores_clean_output(model, prompts):
    _, _, tk, cr, _, _ = prompts
    cache: dict = {}
    with torch.no_grad():
        clean = model(tk, cache=cache)
        patched = model(cr, patches={"resid_pre.0": lambda x: cache["resid_pre.0"]})
    torch.testing.assert_close(patched, clean)


def test_ablation_importance(model):
    tk, ans = make_batch(np.random.default_rng(5), 2000)
    assert ablate_head_accuracy(model, tk, ans, 0, 0) < 0.6
    assert mean_ablate_accuracy(model, tk, ans, 0, 0) < 0.6
    assert ablate_head_accuracy(model, tk, ans, 1, 0) > 0.85


# --- superposition and sparse autoencoders ------------------------------------------------

def test_sparse_features_sparsity():
    x = sparse_features(np.random.default_rng(0), 20000, 10, 0.9)
    assert abs((x > 0).float().mean().item() - 0.1) < 0.01
    assert x.max() <= 1


def test_keep_top_baseline_matches_simulation():
    rng = np.random.default_rng(0)
    n, m, s = 20, 5, 0.7
    x = sparse_features(rng, 200_000, n, s).numpy()
    pred = x.copy()
    pred[:, m:] = x[:, m:].mean(axis=0)   # best constant for the dropped features
    assert ((pred - x) ** 2).mean() == pytest.approx(keep_top_features_loss(n, m, s), rel=0.02)


def test_superposition_beats_no_superposition_when_sparse(toy):
    assert represented_features(toy) >= 18            # 20 features in 5 dimensions
    assert reconstruction_loss(toy, 0.97) < 0.5 * keep_top_features_loss(20, 5, 0.97)


def test_dense_features_are_not_in_superposition():
    dense = train_toy(20, 5, 0.0, steps=1500)
    assert reconstruction_loss(dense, 0.0) > 0.9 * keep_top_features_loss(20, 5, 0.0)


def test_sae_recovers_true_features(toy, toy_acts):
    sae = train_sae(toy_acts, 40, 0.3, steps=6000)
    norms = sae.W_dec.norm(dim=0)
    torch.testing.assert_close(norms, torch.ones_like(norms))
    rec = feature_recovery(toy.W.detach(), sae)
    assert (rec > 0.95).sum() >= 18


def test_topk_sae_and_splice(toy, toy_acts):
    sae = train_topk_sae(toy_acts, 40, k=2, steps=2000)
    spliced, original = sae_splice_loss(toy, sae, 0.97)
    assert spliced < 3 * original + 0.01
