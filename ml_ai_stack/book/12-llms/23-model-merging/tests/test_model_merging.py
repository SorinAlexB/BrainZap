import copy

import pytest
import torch

from model_merging import (UpcycledFFN, accuracy, apply_vectors, average, barrier, concat_lora, dare, depth_upscale,
                           digits_data, ensemble_accuracy, flat, interference, interpolation_losses, lora_delta,
                           make_mlp, pretrain_base, slerp, slerp_models, stack_gpt, subset, task_accuracy,
                           task_vector, ties_merge, train_units, trim, with_flat)

torch.set_num_threads(1)
XTR, XTE, YTR, YTE = digits_data(0)
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


@pytest.fixture(scope="module")
def models():
    base = pretrain_base(0)
    fts = [train_units(copy.deepcopy(base), XTR, YTR, cl, steps=120, lr=1e-2, seed=k, hidden_lr_scale=0.1) for k, cl in enumerate(TASKS)]
    return base, fts


def test_flat_roundtrip_and_task_vector(models):
    base, fts = models
    v = flat(fts[0])
    assert torch.equal(flat(with_flat(base, v)), v)
    tau = task_vector(fts[0], base)
    assert torch.allclose(flat(base) + tau, v)
    assert torch.allclose(flat(apply_vectors(base, [tau], 1.0)), v)


def test_task_arithmetic_adds_abilities_and_negation_removes_one(models):
    base, fts = models
    tv = [task_vector(m, base) for m in fts]
    merged = apply_vectors(base, tv, 0.3)
    assert accuracy(merged, XTE, YTE) > 0.6 and accuracy(merged, XTE, YTE) > max(accuracy(m, XTE, YTE) for m in fts) + 0.3
    assert sum(task_accuracy(merged, XTE, YTE, cl) > 0.6 for cl in TASKS) >= 4
    neg = apply_vectors(base, [tv[0]], -1.0)
    assert task_accuracy(neg, XTE, YTE, TASKS[0]) < task_accuracy(fts[0], XTE, YTE, TASKS[0]) - 0.3


def test_average_is_mean_of_flat_vectors(models):
    _, fts = models
    avg = average(fts)
    assert torch.allclose(flat(avg), torch.stack([flat(m) for m in fts]).mean(0), atol=1e-6)


def test_interpolation_barrier_same_base_vs_independent():
    allc = tuple(range(10))
    base = pretrain_base(0, steps=40, hidden=32)
    a = train_units(copy.deepcopy(base), XTR, YTR, allc, steps=100, lr=2e-3, seed=0)
    b = train_units(copy.deepcopy(base), XTR, YTR, allc, steps=100, lr=3e-3, seed=1)
    c = train_units(make_mlp(11, 32), XTR, YTR, allc, steps=300, lr=3e-3, seed=0)
    d = train_units(make_mlp(12, 32), XTR, YTR, allc, steps=300, lr=3e-3, seed=1)
    same = interpolation_losses(a, b, XTE, YTE, n=7)
    indep = interpolation_losses(c, d, XTE, YTE, n=7)
    assert barrier(same) <= 0.01 and barrier(indep) > 0.03
    assert len(same) == 7 and barrier([1.0, 2.0, 1.0]) == 1.0 and barrier([1.0, 0.5, 2.0]) == 0.0


def test_slerp_endpoints_and_norm():
    a, b = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 3.0])
    assert torch.allclose(slerp(0.0, a, b), a) and torch.allclose(slerp(1.0, a, b), b)
    mid = slerp(0.5, a, b)
    assert mid.norm().item() == pytest.approx(3.0, rel=1e-6)                 # stays on the circle
    assert ((a + b) / 2).norm().item() < 3.0                                  # the linear midpoint falls inside it
    par = slerp(0.5, torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0]))      # parallel: linear fallback
    assert torch.allclose(par, torch.tensor([1.5, 3.0]))
    assert torch.equal(slerp(0.5, torch.zeros(2), b), 0.5 * b)


def test_slerp_models_changes_every_tensor_consistently(models):
    _, fts = models
    out = slerp_models(0.5, fts[0], fts[1])
    for po, pa, pb in zip(out.parameters(), fts[0].parameters(), fts[1].parameters()):
        assert po.shape == pa.shape
    e0 = slerp_models(0.0, fts[0], fts[1])
    assert torch.allclose(flat(e0), flat(fts[0]), atol=1e-5)


def test_trim_and_ties_sign_election_hand_case():
    assert trim(torch.tensor([0.1, -5.0, 2.0, 0.3]), 0.5).tolist() == [0.0, -5.0, 2.0, 0.0]
    vs = [torch.tensor([4.0, 1.0, 0.0, -2.0]), torch.tensor([-1.0, 2.0, 0.0, -4.0]), torch.tensor([-1.0, 3.0, 5.0, 2.0])]
    merged = ties_merge(vs, keep=1.0)
    # entry 0: mass 2 > 0, agree {4} -> 4;  entry 1: all positive, mean 2;  entry 2: only the third -> 5;
    # entry 3: mass -4, agree {-2, -4} -> -3
    assert merged.tolist() == [4.0, 2.0, 5.0, -3.0]
    assert interference(vs) == pytest.approx(2 / 4)                           # entries 0 and 3 conflict; entry 2 is touched by one vector


def test_ties_removes_sign_conflicts(models):
    base, fts = models
    tv = [task_vector(m, base) for m in fts]
    trimmed = [trim(v, 0.2) for v in tv]
    assert interference(trimmed) < interference(tv)


def test_dare_preserves_expectation_by_monte_carlo():
    v = torch.linspace(-1, 2, 50)
    g = torch.Generator().manual_seed(0)
    mean = torch.stack([dare(v, 0.7, g) for _ in range(20000)]).mean(0)
    assert torch.allclose(mean, v, atol=0.06)
    out = dare(v, 0.5, torch.Generator().manual_seed(1))
    assert set(((out / v)[v != 0]).round(decimals=4).tolist()) <= {0.0, 2.0}


def test_depth_upscale_counts_and_copies():
    blocks = [torch.nn.Linear(2, 2) for _ in range(4)]
    up = depth_upscale(blocks, 1)
    assert len(up) == 6
    assert torch.equal(up[0].weight, blocks[0].weight) and torch.equal(up[3].weight, blocks[1].weight)
    assert up[2] is not blocks[2] and up[2].weight is not up[4].weight


def test_stack_gpt_shapes_and_forward():
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[2] / "13-lora-and-peft" / "src"))
    from lora_gpt import GPTConfig, TinyGPT
    torch.manual_seed(0)
    g = TinyGPT(GPTConfig(vocab_size=20, block_size=16, n_layer=4, n_head=2, d_model=16))
    s = stack_gpt(g, 1)
    assert len(s.blocks) == 6 and torch.equal(s.tok_emb.weight, g.tok_emb.weight)
    assert s(torch.randint(0, 20, (2, 8))).shape == (2, 8, 20)


def test_upcycled_ffn_matches_dense_at_initialisation():
    torch.manual_seed(0)
    dense = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8))
    moe = UpcycledFFN(dense, 8, n_experts=4, top_k=2)
    x = torch.randn(3, 5, 8)
    assert torch.allclose(moe(x), dense(x), atol=1e-5)


def test_concatenated_lora_equals_sum_of_updates():
    g = torch.Generator().manual_seed(0)
    B1, A1 = torch.randn(10, 2, generator=g), torch.randn(2, 7, generator=g)
    B2, A2 = torch.randn(10, 3, generator=g), torch.randn(3, 7, generator=g)
    B, A = concat_lora(B1, A1, 4.0, B2, A2, 6.0)
    assert B.shape == (10, 5) and A.shape == (5, 7)
    assert torch.allclose(B @ A, lora_delta(B1, A1, 4.0) + lora_delta(B2, A2, 6.0), atol=1e-5)


def test_ensemble_accuracy_and_subset(models):
    _, fts = models
    assert 0.0 <= ensemble_accuracy(fts, XTE, YTE) <= 1.0
    x, y = subset(XTE, YTE, (3,))
    assert set(y.tolist()) == {3} and len(x) == len(y)
