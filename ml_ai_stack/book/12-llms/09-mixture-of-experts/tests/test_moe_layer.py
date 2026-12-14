import math

import pytest
import torch
from torch.nn import functional as F

from moe_layer import (CharTokenizer, Expert, MoEConfig, MoEGPT, MoELayer, assign_with_capacity, eval_loss,
                       expert_capacity, expert_params, get_batch, importance_loss, load_balancing_loss, moe_ffn_params,
                       router_z_loss, top_k_gates, train_moe)
from moe_solutions import (balance_from_cv, capacity_drops, expert_choice_route, ffn_counts, z_loss_grad)


def test_top_k_gates_properties():
    logits = torch.randn(20, 6, generator=torch.Generator().manual_seed(0))
    for k in (1, 2, 3):
        g, idx, probs = top_k_gates(logits, k, renormalize=True)
        assert torch.allclose(g.sum(1), torch.ones(20), atol=1e-6)
        assert (idx == logits.topk(k, dim=1).indices).all()
        g2, _, _ = top_k_gates(logits, k, renormalize=False)
        assert torch.allclose(g2, probs.gather(1, idx)) and (g2.sum(1) <= 1 + 1e-6).all()
    assert torch.allclose(top_k_gates(logits, 6, True)[0], logits.softmax(-1).gather(1, logits.topk(6, 1).indices))


def test_k1_renormalized_gate_is_one_and_router_gets_no_gradient():
    torch.manual_seed(0)
    x = torch.randn(32, 8)
    norms = {}
    for renorm in (True, False):
        layer = MoELayer(8, 16, 4, k=1, renormalize=renorm)
        layer(x)[0].pow(2).sum().backward()
        norms[renorm] = layer.router.weight.grad.norm().item()
    assert norms[True] == 0.0 and norms[False] > 1e-3


def test_layer_matches_per_token_loop():
    torch.manual_seed(1)
    for k, renorm in [(1, False), (2, True), (3, True)]:
        layer = MoELayer(8, 16, 4, k=k, renormalize=renorm)
        with torch.no_grad():
            layer.router.weight.normal_(std=1.0)
        x = torch.randn(11, 8)
        y, _ = layer(x)
        ref = []
        for v in x:
            g, i, _ = top_k_gates(layer.router(v[None]), k, renorm)
            ref.append(sum(g[0, j] * layer.experts[int(i[0, j])](v[None])[0] for j in range(k)))
        assert torch.allclose(y, torch.stack(ref), atol=1e-5)


def test_balance_loss_reference_values():
    E, N = 4, 8
    assert load_balancing_loss(torch.full((N, E), 0.25), torch.arange(N).remainder(E).unsqueeze(1), E).item() == pytest.approx(1.0)
    collapsed = torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1)
    assert load_balancing_loss(collapsed, torch.zeros(N, 1, dtype=torch.long), E).item() == pytest.approx(E)
    soft = torch.tensor([[0.4, 0.2, 0.2, 0.2]]).repeat(N, 1)
    assert load_balancing_loss(soft, torch.zeros(N, 1, dtype=torch.long), E).item() == pytest.approx(1.6)


def test_balance_loss_top_k_uniform_is_one_for_any_k():
    E, N = 4, 8
    probs = torch.full((N, E), 0.25)
    idx = torch.stack([torch.arange(N) % E, (torch.arange(N) + 1) % E], 1)
    assert load_balancing_loss(probs, idx, E).item() == pytest.approx(1.0)


def test_balance_loss_gradient_formula():
    E, N = 5, 20
    probs = torch.softmax(torch.randn(N, E, generator=torch.Generator().manual_seed(3)), -1).requires_grad_(True)
    idx = probs.detach().argmax(1, keepdim=True)
    load_balancing_loss(probs, idx, E).backward()
    f = torch.bincount(idx.flatten(), minlength=E).float() / N
    assert torch.allclose(probs.grad, (E * f / N).expand(N, E))


def test_balance_loss_is_not_bounded_below_by_one():
    """Counterexample: skewed load with arranged probabilities scores below 1, so the loads must be monitored too."""
    probs = torch.tensor([[0.5, 0.5]] * 9 + [[0.0, 1.0]])
    idx = torch.tensor([[0]] * 9 + [[1]])
    assert load_balancing_loss(probs, idx, 2).item() == pytest.approx(0.92)


def test_balance_from_cv_equals_loss_when_probs_match_loads():
    f = torch.tensor([0.5, 0.25, 0.125, 0.125])
    N = 8
    idx = torch.tensor([[0]] * 4 + [[1]] * 2 + [[2]] + [[3]])
    probs = f.expand(N, 4)
    assert load_balancing_loss(probs, idx, 4).item() == pytest.approx(balance_from_cv(f))
    assert balance_from_cv(torch.full((4,), 0.25)) == pytest.approx(1.0)


def test_importance_loss_matches_cv_squared():
    gates = torch.tensor([[0.6, 0.4], [0.9, 0.1], [0.5, 0.5]])
    idx = torch.tensor([[0, 1], [0, 2], [1, 2]])
    imp = torch.tensor([1.5, 0.9, 0.6])
    expect = imp.var(unbiased=False) / imp.mean() ** 2
    assert importance_loss(gates, idx, 3).item() == pytest.approx(expect.item(), rel=1e-5)
    balanced = importance_loss(torch.ones(3, 1), torch.tensor([[0], [1], [2]]), 3)
    assert balanced.item() == pytest.approx(0, abs=1e-6)


def test_z_loss_and_gradient():
    lg = torch.randn(6, 5, generator=torch.Generator().manual_seed(2), requires_grad=True)
    z = torch.logsumexp(lg.detach(), -1)
    assert router_z_loss(lg).item() == pytest.approx((z ** 2).mean().item())
    router_z_loss(lg).backward()
    assert torch.allclose(lg.grad, z_loss_grad(lg.detach()), atol=1e-6)


def test_capacity_formula_and_drops_match_brute_force():
    assert expert_capacity(64, 4, 2, 1.25) == 40 and expert_capacity(10, 4, 1, 1.0) == 3
    idx = [[0, 1], [0, 1], [0, 2], [0, 3], [1, 0], [2, 0], [0, 2], [3, 1]]
    keep = assign_with_capacity(torch.tensor(idx), 4, expert_capacity(8, 4, 2, 1.0))
    assert int((~keep).sum()) == capacity_drops(idx, 4, 1.0) == 3
    assert not keep[6, 0] and not keep[4, 1] and not keep[5, 1]
    big = assign_with_capacity(torch.tensor(idx), 4, 100)
    assert big.all()


def test_capacity_never_exceeded_and_dropped_tokens_get_zero_output():
    torch.manual_seed(0)
    layer = MoELayer(8, 16, 4, k=1, capacity_factor=0.5)
    with torch.no_grad():
        layer.router.weight.normal_(std=2.0)
    x = torch.randn(32, 8)
    y, s = layer(x)
    cap = expert_capacity(32, 4, 1, 0.5)
    for e in range(4):
        assert int(((s["idx"] == e) & s["keep"]).sum()) <= cap
    dropped = ~s["keep"].squeeze(1)
    assert dropped.any() and (y[dropped] == 0).all() and (y[~dropped] != 0).any()


def test_parameter_formulas_match_modules():
    d, dff, E, k = 12, 20, 5, 2
    layer = MoELayer(d, dff, E, k)
    total, active = moe_ffn_params(d, dff, E, k)
    assert sum(p.numel() for p in layer.parameters()) == total
    assert sum(p.numel() for p in layer.experts[0].parameters()) == expert_params(d, dff)
    assert active == k * expert_params(d, dff) + d * E
    t, a, r = ffn_counts(1024, 4096, 64, 2)
    assert (t, a) == moe_ffn_params(1024, 4096, 64, 2) and r == pytest.approx(31.88, abs=0.01)


def test_mixtral_arithmetic_matches_paper():
    dm, L, dff, heads, kv, vocab, E, k = 4096, 32, 14336, 32, 8, 32000, 8, 2
    dh = dm // heads
    attn = 2 * dm * heads * dh + 2 * dm * kv * dh
    expert, router, embed = 3 * dm * dff, dm * E, 2 * vocab * dm
    total = L * (attn + E * expert + router) + embed
    active = L * (attn + k * expert + router) + embed
    assert total / 1e9 == pytest.approx(46.7, abs=0.05) and active / 1e9 == pytest.approx(12.9, abs=0.05)


def test_expert_choice_routing_is_perfectly_balanced():
    lg = torch.randn(256, 8, generator=torch.Generator().manual_seed(0))
    r = expert_choice_route(lg, 2, 1.0)
    assert (r.sum(0) == 64).all() and r.sum().item() / 256 == 2.0
    p = lg.softmax(-1)
    for e in range(8):
        assert p[r[:, e], e].min() >= p[~r[:, e], e].max()          # each expert took its best tokens


@pytest.fixture(scope="module")
def tiny_text():
    text = open(__import__("pathlib").Path(__file__).resolve().parents[2] / "01-language-modeling" / "data" / "tinyshakespeare.txt",
                encoding="utf-8").read()[:60000]
    tok = CharTokenizer(text)
    return tok, torch.tensor(tok.encode(text))


def test_moe_gpt_shapes_initial_loss_and_training(tiny_text):
    tok, data = tiny_text
    torch.manual_seed(0)
    m = MoEGPT(MoEConfig(tok.vocab_size, k=2, d_ff=64, renormalize=True))
    x, y = get_batch(data, 32, 8, torch.Generator().manual_seed(0))
    logits, loss, aux = m(x, y)
    assert logits.shape == (8, 32, tok.vocab_size)
    assert loss.item() == pytest.approx(math.log(tok.vocab_size), abs=0.15)
    assert 0.9 < aux.item() < 1.3
    before = eval_loss(m, data, batches=3, batch=16)
    hist = train_moe(m, data, steps=60, batch=16)
    assert eval_loss(m, data, batches=3, batch=16) < before - 0.3
    assert len(hist["ce"]) == 60


def test_dense_variant_has_no_aux_and_balance_loss_reduces_imbalance(tiny_text):
    tok, data = tiny_text
    torch.manual_seed(0)
    dense = MoEGPT(MoEConfig(tok.vocab_size, dense=True))
    x, y = get_batch(data, 32, 4, torch.Generator().manual_seed(0))
    assert dense(x, y)[2].item() == 0.0
    spread = {}
    for alpha in (0.0, 0.2):
        torch.manual_seed(0)
        m = MoEGPT(MoEConfig(tok.vocab_size, k=1, d_ff=64))
        train_moe(m, data, steps=120, batch=16, aux_weight=alpha)
        m.eval()
        with torch.no_grad():
            m(x, y)
        spread[alpha] = max(s["load"].max().item() for s in m.last_stats)
    assert spread[0.2] <= spread[0.0] + 0.02
