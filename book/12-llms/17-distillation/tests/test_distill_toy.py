import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from distill_toy import (CharLM, context_matrix, distillation_loss, entropy, fit_classifier, generate_streams,  # noqa: E402
                         greedy_match, kl_soft, make_mlp, mean_kl, mean_nll, soft_cross_entropy, soft_probs,
                         student_probs, train_char_student)
import distillation_solutions as sol  # noqa: E402


def test_soft_probs_temperature():
    z = torch.tensor([2.0, 1.0, 0.0])
    assert torch.allclose(soft_probs(z, 1.0), torch.softmax(z, 0))
    assert soft_probs(z, 100.0).max() < 0.35 and soft_probs(z, 0.01).max() > 0.999
    assert soft_probs(z, 3.0).sum().item() == pytest.approx(1.0)


def test_kl_properties_and_reference():
    torch.manual_seed(0)
    z, w = torch.randn(7, 5), torch.randn(7, 5)
    T = 2.5
    assert kl_soft(w, w, T).item() == pytest.approx(0.0, abs=1e-7)
    assert kl_soft(z, w, T).item() > 0
    ref = F.kl_div(F.log_softmax(z / T, -1), F.softmax(w / T, -1), reduction="batchmean")
    assert torch.allclose(kl_soft(z, w, T), ref, atol=1e-6)


def test_cross_entropy_is_kl_plus_entropy_with_same_gradient():
    torch.manual_seed(1)
    z = torch.randn(4, 6, requires_grad=True)
    w = 2 * torch.randn(4, 6)
    T = 3.0
    p = soft_probs(w, T)
    H = -(p * p.log()).sum(-1).mean()
    assert torch.allclose(soft_cross_entropy(z, w, T), kl_soft(z, w, T) + H, atol=1e-6)
    g1, = torch.autograd.grad(kl_soft(z, w, T), z)
    g2, = torch.autograd.grad(soft_cross_entropy(z, w, T), z)
    assert torch.allclose(g1, g2, atol=1e-7)
    assert torch.allclose(g1, (soft_probs(z, T) - p).detach() / (T * 4), atol=1e-7)


def test_t_squared_keeps_gradient_scale_at_high_temperature():
    torch.manual_seed(2)
    K = 10
    z = torch.randn(1, K); z -= z.mean()
    v = 2 * torch.randn(1, K); v -= v.mean()
    limit = ((z - v) / K).norm().item()
    for T in [16.0, 64.0]:
        zz = z.clone().requires_grad_(True)
        g, = torch.autograd.grad(kl_soft(zz, v, T), zz)
        assert T * T * g.norm().item() == pytest.approx(limit, rel=0.1)
    zz = z.clone().requires_grad_(True)
    g1, = torch.autograd.grad(kl_soft(zz, v, 1.0), zz)
    g16, = torch.autograd.grad(kl_soft(zz, v, 16.0), zz)
    assert g16.norm() < 0.01 * g1.norm()


def test_distillation_loss_combination():
    torch.manual_seed(3)
    z, w = torch.randn(5, 4), torch.randn(5, 4)
    y = torch.randint(0, 4, (5,))
    T, a = 2.0, 0.3
    expected = a * T * T * kl_soft(z, w, T) + (1 - a) * F.cross_entropy(z, y)
    assert torch.allclose(distillation_loss(z, w, y, T, a), expected)
    assert torch.allclose(distillation_loss(z, w, None, T), T * T * kl_soft(z, w, T))
    assert torch.allclose(distillation_loss(z, w, y, T, 0.0), F.cross_entropy(z, y))


def test_student_learns_from_teacher_without_labels():
    torch.manual_seed(0)
    x = torch.randn(400, 6)
    y = (x[:, 0] + x[:, 1] > 0).long()
    teacher = make_mlp(6, (32,), 2, seed=0)
    fit_classifier(teacher, x, lambda lg, ix: F.cross_entropy(lg, y[ix]), epochs=40)
    with torch.no_grad():
        tl = teacher(x)
    student = make_mlp(6, (4,), 2, seed=1)
    fit_classifier(student, x, lambda lg, ix: distillation_loss(lg, tl[ix], None, 2.0), epochs=60)
    agree = (student(x).argmax(1) == tl.argmax(1)).float().mean().item()
    assert agree > 0.9


def test_char_model_shapes_generation_and_metrics():
    V, C = 7, 3
    m = CharLM(V, C, d_emb=4, hidden=8)
    prompts = np.zeros((5, C), dtype=np.int64)
    out = generate_streams(m, prompts, 10, seed=0)
    assert out.shape == (5, C + 10)
    g1 = generate_streams(m, prompts, 10, greedy=True)
    assert (g1 == generate_streams(m, prompts, 10, greedy=True)).all()
    x, y = context_matrix(np.arange(10) % V, C)
    assert x.shape == (7, 3) and y.shape == (7,) and (x[0] == [0, 1, 2]).all() and y[0] == 3
    p = np.full((4, V), 1 / V)
    assert mean_nll(p, np.zeros(4, dtype=int)) == pytest.approx(math.log(V))
    assert mean_kl(p, p) == pytest.approx(0.0, abs=1e-9)
    assert entropy(p) == pytest.approx(math.log(V))
    assert greedy_match(m, m, prompts, 8) == (1.0, 8.0)


def test_soft_targets_train_char_student_toward_teacher():
    torch.manual_seed(0)
    V, C = 5, 2
    data = np.random.default_rng(0).integers(0, V, 3000)
    x, y = context_matrix(data, C)
    teacher = CharLM(V, C, d_emb=6, hidden=32, seed=0)
    train_char_student(teacher, x, y, None, steps=200, seed=0)
    pt = student_probs(teacher, x)
    student = CharLM(V, C, d_emb=3, hidden=8, seed=1)
    before = mean_kl(pt, student_probs(student, x))
    train_char_student(student, x, None, pt, steps=300, seed=0)
    assert mean_kl(pt, student_probs(student, x)) < 0.5 * before


# ---- solutions ----

def test_solution_soft_grad():
    z = torch.zeros(1, 3, requires_grad=True)
    v = torch.tensor([[2.0, 1.0, 0.0]])
    auto, = torch.autograd.grad(kl_soft(z, v, 2.0), z)
    assert torch.allclose(sol.soft_grad(z.detach(), v, 2.0), auto, atol=1e-7)
    assert sol.soft_grad(z.detach(), v, 2.0)[0].tolist() == pytest.approx([-0.0864, 0.0133, 0.0732], abs=2e-3)


def test_solution_soft_ce_floor():
    v = torch.tensor([4.0, 1.0, 0.0, 0.0])
    assert sol.soft_ce_floor(v, 1.0) == pytest.approx(0.3552, abs=2e-3)
    assert sol.soft_ce_floor(v, 4.0) == pytest.approx(1.2858, abs=0.01)
    assert soft_cross_entropy(v[None], v[None], 4.0).item() == pytest.approx(sol.soft_ce_floor(v, 4.0), abs=1e-6)


def test_solution_label_smoothing():
    torch.manual_seed(0)
    logits, y = torch.randn(9, 5), torch.randint(0, 5, (9,))
    assert torch.allclose(sol.smoothed_loss(logits, y, 0.2), F.cross_entropy(logits, y, label_smoothing=0.2), atol=1e-6)


def test_solution_temperature_for_top_prob():
    v = torch.tensor([3.0, 1.0, 0.0, -1.0])
    T = sol.temperature_for_top_prob(v, 0.5)
    assert soft_probs(v, T).max().item() == pytest.approx(0.5, abs=1e-4)
    assert T > 1.0


def test_solution_variance_soft_is_smaller():
    hard, soft = sol.gradient_variance(n_samples=20, n_trials=200)
    assert soft < hard


def test_solution_digits_example_temperature():
    T = sol.digits_example_temperature(0.5)
    assert 4.0 < T < 8.0                      # the README shows top probability 0.629 at T = 4 and 0.340 at T = 8
    assert T == pytest.approx(5.23, abs=0.05)
