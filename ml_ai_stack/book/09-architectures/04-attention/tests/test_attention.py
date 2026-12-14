import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from attention_core import (MultiHeadAttention, additive_scores, attention_flops, causal_mask,
                            scaled_dot_product_attention, softmax)
from attention_solutions import (attention_backward, attention_matrix_bytes, grouped_query_attention,
                                 soft_lookup, softmax_jacobian)

T = lambda a: torch.tensor(a)  # noqa: E731


def torch_mha_from(ours: MultiHeadAttention) -> nn.MultiheadAttention:
    ref = nn.MultiheadAttention(ours.E, ours.h, batch_first=True).double()
    with torch.no_grad():
        ref.in_proj_weight.copy_(T(ours.in_proj_weight))
        ref.in_proj_bias.copy_(T(ours.in_proj_bias))
        ref.out_proj.weight.copy_(T(ours.out_proj_weight))
        ref.out_proj.bias.copy_(T(ours.out_proj_bias))
    return ref


def test_softmax_stable_and_normalized():
    a = np.array([[1000.0, 1001.0, 999.0], [-5.0, 0.0, 5.0]])
    p = softmax(a)
    np.testing.assert_allclose(p.sum(-1), 1.0)
    np.testing.assert_allclose(p, torch.softmax(T(a), -1).numpy())


def test_sdpa_matches_torch():
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(2, 3, 5, 4)), rng.normal(size=(2, 3, 7, 4)), rng.normal(size=(2, 3, 7, 6))
    out, w = scaled_dot_product_attention(q, k, v)
    np.testing.assert_allclose(out, F.scaled_dot_product_attention(T(q), T(k), T(v)).numpy(), atol=1e-12)
    np.testing.assert_allclose(w.sum(-1), 1.0)


def test_causal_matches_torch_and_blocks_future():
    rng = np.random.default_rng(1)
    q, k, v = (rng.normal(size=(2, 6, 4)) for _ in range(3))
    out, w = scaled_dot_product_attention(q, k, v, causal_mask(6))
    ref = F.scaled_dot_product_attention(T(q), T(k), T(v), is_causal=True).numpy()
    np.testing.assert_allclose(out, ref, atol=1e-12)
    assert np.all(w[:, np.triu_indices(6, 1)[0], np.triu_indices(6, 1)[1]] == 0)
    # Changing a future value must not change earlier outputs.
    v2 = v.copy()
    v2[:, -1] += 100.0
    out2, _ = scaled_dot_product_attention(q, k, v2, causal_mask(6))
    np.testing.assert_allclose(out2[:, :-1], out[:, :-1])


def test_bool_mask_matches_torch_sdpa():
    rng = np.random.default_rng(2)
    q, k, v = rng.normal(size=(1, 4, 3)), rng.normal(size=(1, 5, 3)), rng.normal(size=(1, 5, 2))
    mask = rng.random((4, 5)) > 0.4
    mask[:, 0] = True                      # every query keeps at least one key
    out, _ = scaled_dot_product_attention(q, k, v, mask)
    np.testing.assert_allclose(out, F.scaled_dot_product_attention(T(q), T(k), T(v), attn_mask=T(mask)).numpy(),
                               atol=1e-12)


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_multihead_matches_torch(heads):
    rng = np.random.default_rng(heads)
    E = 8
    ours = MultiHeadAttention(E, heads, rng)
    ours.in_proj_bias = rng.normal(size=3 * E)
    ours.out_proj_bias = rng.normal(size=E)
    ref = torch_mha_from(ours)
    x, mem = rng.normal(size=(2, 5, E)), rng.normal(size=(2, 7, E))
    # cross-attention with a padding mask
    pad = np.zeros((2, 7), dtype=bool)
    pad[1, 4:] = True
    o, w = ours(x, mem, mem, key_padding_mask=pad)
    ro, rw = ref(T(x), T(mem), T(mem), key_padding_mask=T(pad))
    np.testing.assert_allclose(o, ro.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(w, rw.detach().numpy(), atol=1e-12)
    # causal self-attention: nn.MultiheadAttention's boolean mask means True = blocked
    o, w = ours(x, x, x, attn_mask=causal_mask(5))
    ro, rw = ref(T(x), T(x), T(x), attn_mask=T(~causal_mask(5)))
    np.testing.assert_allclose(o, ro.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(w, rw.detach().numpy(), atol=1e-12)


def test_self_attention_is_permutation_equivariant():
    rng = np.random.default_rng(3)
    mha = MultiHeadAttention(8, 2, rng)
    x = rng.normal(size=(1, 6, 8))
    perm = rng.permutation(6)
    out, _ = mha(x, x, x)
    out_p, _ = mha(x[:, perm], x[:, perm], x[:, perm])
    np.testing.assert_allclose(out_p, out[:, perm], atol=1e-12)


def test_additive_scores_shape_and_value():
    rng = np.random.default_rng(4)
    q, k = rng.normal(size=(3, 5)), rng.normal(size=(4, 6))
    W_q, W_k, w_v = rng.normal(size=(7, 5)), rng.normal(size=(7, 6)), rng.normal(size=7)
    s = additive_scores(q, k, W_q, W_k, w_v)
    assert s.shape == (3, 4)
    assert s[2, 1] == pytest.approx(w_v @ np.tanh(W_q @ q[2] + W_k @ k[1]))


def test_flops_quadratic():
    assert attention_flops(2000, 64) == 4 * attention_flops(1000, 64)


# ---- exercise solutions -------------------------------------------------------------------

def test_soft_lookup_becomes_hard_lookup():
    keys = np.eye(3)
    values = np.array([[10.0], [20.0], [30.0]])
    query = np.array([0.1, 0.9, 0.2])
    np.testing.assert_allclose(soft_lookup(query, keys, values, temperature=1e-3), [20.0])
    assert 10 < soft_lookup(query, keys, values, temperature=1.0)[0] < 30


def test_attention_matrix_bytes():
    assert attention_matrix_bytes(8192, heads=32) == 4 * 2 ** 30


def test_softmax_jacobian_matches_autograd_and_saturates():
    s = np.array([0.5, -1.0, 2.0, 0.0])
    ref = torch.autograd.functional.jacobian(lambda z: torch.softmax(z, 0), T(s)).numpy()
    np.testing.assert_allclose(softmax_jacobian(s), ref, atol=1e-12)
    assert np.abs(softmax_jacobian(20 * s)).max() < 1e-6 < np.abs(softmax_jacobian(s)).max()


@pytest.mark.parametrize("h_kv,causal", [(1, False), (2, True), (4, False)])
def test_grouped_query_attention_matches_torch(h_kv, causal):
    rng = np.random.default_rng(5)
    q = rng.normal(size=(2, 4, 6, 3))
    k, v = rng.normal(size=(2, h_kv, 6, 3)), rng.normal(size=(2, h_kv, 6, 3))
    ref = F.scaled_dot_product_attention(T(q), T(k), T(v), is_causal=causal, enable_gqa=True).numpy()
    np.testing.assert_allclose(grouped_query_attention(q, k, v, causal), ref, atol=1e-12)


def test_attention_backward_matches_autograd():
    rng = np.random.default_rng(6)
    q, k, v = rng.normal(size=(2, 5, 4)), rng.normal(size=(2, 7, 4)), rng.normal(size=(2, 7, 3))
    g = rng.normal(size=(2, 5, 3))
    tq, tk, tv = (T(a).requires_grad_() for a in (q, k, v))
    (F.scaled_dot_product_attention(tq, tk, tv) * T(g)).sum().backward()
    for ours, ref in zip(attention_backward(q, k, v, g), (tq, tk, tv)):
        np.testing.assert_allclose(ours, ref.grad.numpy(), atol=1e-12)
