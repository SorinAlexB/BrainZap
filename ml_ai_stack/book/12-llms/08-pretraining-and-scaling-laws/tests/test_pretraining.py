import math

import numpy as np
import pytest
import torch

from pretrain_gpt import (TinyConfig, TinyGPT, batch_windows, count_step_flops, dedup_exact, eval_loss,
                          load_char_data, matmul_params, non_embedding_params, normalise, pack, param_groups,
                          pretrain, quality_ok, train_and_eval)
from pretraining_solutions import (budget_for_ratio, dedup_near, exercise1_compute, exercise2_days, exercise2_one_billion,
                                   exercise4_extrapolate, isoflop_numeric)
from scaling_laws import (CHINCHILLA, chinchilla_loss, chinchilla_optimal, fit_power_law, fit_power_law_fixed_floor,
                          fit_power_law_with_floor, tokens_per_param_rule, training_flops, warmup_cosine)

from pathlib import Path

DATA = str(Path(__file__).resolve().parents[2] / "01-language-modeling" / "data" / "tinyshakespeare.txt")


def test_training_flops_known_values():
    assert training_flops(1e9, 2e10) == pytest.approx(1.2e20)
    assert training_flops(70e9, 1.4e12) == pytest.approx(5.88e23)
    assert training_flops(175e9, 300e9) == pytest.approx(3.15e23)


@pytest.mark.parametrize("d", [16, 32])
def test_weight_flops_are_exactly_six_times_matmul_params_per_token(d):
    cfg = TinyConfig(62, d_model=d)
    f = count_step_flops(TinyGPT(cfg), 4, 64)
    assert f["weights"] == 6 * matmul_params(cfg) * 4 * 64
    assert f["total"] == f["weights"] + f["attention"]


def test_forward_is_a_third_of_the_weight_flops():
    cfg = TinyConfig(62, d_model=16)
    m = TinyGPT(cfg)
    fwd = count_step_flops(m, 4, 64, forward_only=True)
    both = count_step_flops(m, 4, 64)
    assert fwd["weights"] * 3 == both["weights"]
    assert fwd["weights"] == 2 * matmul_params(cfg) * 4 * 64


def test_non_embedding_params_formula():
    cfg = TinyConfig(62, d_model=32, n_layers=2)
    m = TinyGPT(cfg)
    d, L = 32, 2
    expected = L * (12 * d * d + 13 * d) + 2 * d          # blocks with biases and two LayerNorms, plus final LN
    assert non_embedding_params(m) == expected
    assert sum(p.numel() for p in m.parameters()) == expected + 62 * d + 64 * d


def test_model_shapes_and_initial_loss_near_ln_v():
    torch.manual_seed(0)
    m = TinyGPT(TinyConfig(62, d_model=16))
    x = torch.randint(0, 62, (3, 10))
    assert m(x).shape == (3, 10, 62)
    train, val, V = load_char_data(DATA)
    assert V == 62 and len(train) == 269_881 and len(val) == 29_987
    assert eval_loss(m, val, n_windows=64) == pytest.approx(math.log(62), abs=0.05)


def test_causal_mask_no_leak_from_future():
    torch.manual_seed(0)
    m = TinyGPT(TinyConfig(62, d_model=16)).eval()
    x = torch.randint(0, 62, (1, 12))
    y = x.clone()
    y[0, 8:] = (y[0, 8:] + 1) % 62
    assert torch.allclose(m(x)[0, :8], m(y)[0, :8], atol=1e-6)


def test_param_groups_decay_only_matrices():
    m = TinyGPT(TinyConfig(62, d_model=16))
    g = param_groups(m, 0.1)
    assert g[0]["weight_decay"] == 0.1 and g[1]["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in g[0]["params"]) and all(p.dim() < 2 for p in g[1]["params"])
    assert len(g[0]["params"]) + len(g[1]["params"]) == len(list(m.parameters()))


def test_batch_windows_targets_are_shifted_inputs():
    data = torch.arange(1000)
    x, y = batch_windows(data, 16, 5, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (5, 16)
    assert torch.equal(y, x + 1)


def test_pretrain_reduces_loss():
    train, val, V = load_char_data(DATA)
    torch.manual_seed(0)
    m = TinyGPT(TinyConfig(V, d_model=16))
    losses = pretrain(m, train, 80, seed=0)
    assert np.mean(losses[-10:]) < np.mean(losses[:10]) - 0.5


def test_larger_model_is_better_with_same_steps():
    train, val, V = load_char_data(DATA)
    small = train_and_eval(train, val, V, 8, steps=60)
    big = train_and_eval(train, val, V, 32, steps=60)
    assert big["N"] > small["N"] and big["val_loss"] < small["val_loss"]
    assert small["tokens"] == 60 * 32 * 64


def test_warmup_cosine_shape_and_torch_match():
    assert warmup_cosine(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert warmup_cosine(9, 100, 1.0, 10) == pytest.approx(1.0)
    assert warmup_cosine(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert warmup_cosine(99, 100, 1.0, 10) == pytest.approx(0.1, abs=1e-2)
    total, w, peak = 60, 6, 0.01
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=peak)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / w, end_factor=1.0, total_iters=w - 1),
              torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - w, eta_min=0.1 * peak)], milestones=[w])
    for s in range(total):
        assert opt.param_groups[0]["lr"] == pytest.approx(warmup_cosine(s, total, peak, w), abs=1e-12)
        opt.step()
        sched.step()


def test_fit_power_law_recovers_parameters_and_matches_linregress():
    x = np.logspace(3, 7, 6)
    a, alpha = fit_power_law(x, 400 * x ** -0.34)
    assert a == pytest.approx(400) and alpha == pytest.approx(0.34)
    rng = np.random.default_rng(0)
    y = 5 * x ** -0.07 * np.exp(rng.normal(0, 0.01, 6))
    from scipy import stats
    fit = stats.linregress(np.log(x), np.log(y))
    assert fit_power_law(x, y)[1] == pytest.approx(-fit.slope)
    with pytest.raises(ValueError):
        fit_power_law([1.0], [1.0])
    with pytest.raises(ValueError):
        fit_power_law([1.0, 2.0], [1.0, -1.0])


def test_fixed_and_free_floor_fits():
    x = np.logspace(3, 8, 8)
    y = 1.7 + 400 * x ** -0.34
    a, alpha = fit_power_law_fixed_floor(x, y, 1.7)
    assert (a, alpha) == pytest.approx((400, 0.34), rel=1e-6)
    with pytest.raises(ValueError):
        fit_power_law_fixed_floor(x, y, 5.0)
    E, a, alpha = fit_power_law_with_floor(x, y)
    assert (E, a, alpha) == pytest.approx((1.7, 400, 0.34), rel=1e-3)
    with pytest.raises(ValueError):
        fit_power_law_with_floor(x[:3], y[:3])


def test_chinchilla_optimum_is_a_minimum_on_the_isoflop_curve():
    for C in (1e18, 1e22, 1e24):
        n, d = chinchilla_optimal(C)
        assert 6 * n * d == pytest.approx(C)
        best = chinchilla_loss(n, d)
        for f in (0.5, 0.9, 1.1, 2.0):
            assert chinchilla_loss(n * f, C / 6 / (n * f)) > best
    n1, _ = chinchilla_optimal(1e20)
    n2, _ = chinchilla_optimal(1e22)
    b, a = CHINCHILLA["beta"], CHINCHILLA["alpha"]
    assert math.log(n2 / n1) / math.log(100) == pytest.approx(b / (a + b))


def test_tokens_per_param_rule_and_chinchilla_point():
    n, d = tokens_per_param_rule(training_flops(70e9, 1.4e12))
    assert n == pytest.approx(70e9) and d == pytest.approx(1.4e12)
    assert training_flops(n, d) == pytest.approx(5.88e23)


def test_data_pipeline():
    docs = ["Hello  World again and again", "hello world AGAIN and again", "!!! ### $$$ 123 456 789 000", "tiny"]
    assert normalise("  Hello   World ") == "hello world"
    assert dedup_exact(docs) == [docs[0], docs[2], docs[3]]
    assert [quality_ok(d) for d in dedup_exact(docs)] == [True, False, False]
    blocks = pack([[1, 2, 3], [4, 5]], block=3, eos=0)
    assert blocks.tolist() == [[1, 2, 3], [0, 4, 5]]          # the final eos is the dropped tail
    assert pack([], 4, 0).numel() == 0


# ---- exercises ----

def test_exercise1_and_2():
    r = exercise1_compute()
    assert r["chinchilla"] == pytest.approx(5.88e23) and r["gopher"] == pytest.approx(5.04e23)
    assert r["chinchilla_tokens_per_param"] == pytest.approx(20.0)
    assert r["gopher_tokens_per_param"] == pytest.approx(300 / 280)
    o = exercise2_one_billion()
    assert o["tokens"] == pytest.approx(2e10) and o["flops"] == pytest.approx(1.2e20)
    assert exercise2_days() == pytest.approx(13.89, abs=0.01)


def test_exercise3_near_duplicates():
    a = "the model reads many documents about science and nature every single day"
    b = "the model reads many documents about science and nature every single night"
    c = "an entirely different sentence that shares nothing with the first one at all here"
    assert dedup_near([a, b, c], n=3, threshold=0.7) == [a, c]
    assert dedup_near([a, b, c], n=3, threshold=0.95) == [a, b, c]
    assert dedup_near([a, a.upper()], n=3, threshold=0.9) == [a]
    assert dedup_near([]) == []


def test_exercise4_extrapolation():
    sizes = np.array([1e5, 1e6, 1e7])
    assert exercise4_extrapolate(sizes, 400 * sizes ** -0.34, 1e8) == pytest.approx(400 * 1e8 ** -0.34)
    floor = 1.7 + 400 * sizes ** -0.34
    wrong = exercise4_extrapolate(sizes, floor, 1e8)
    truth = 1.7 + 400 * 1e8 ** -0.34
    assert wrong == pytest.approx(1.943, abs=0.005) and truth == pytest.approx(2.462, abs=0.005)
    assert truth - wrong > 0.5                                  # a missing floor biases the extrapolation


def test_exercise5_budget_for_ratio():
    for r in (20.0, 50.0):
        n, d = chinchilla_optimal(budget_for_ratio(r))
        assert d / n == pytest.approx(r, rel=1e-9)
    assert budget_for_ratio(20.0) == pytest.approx(7.59e16, rel=1e-2)
    with pytest.raises(ValueError):
        budget_for_ratio(20.0, {**CHINCHILLA, "alpha": 0.3, "beta": 0.3})


def test_exercise5_isoflop_agrees_with_closed_form():
    for C in (1e19, 1e23):
        n, d = isoflop_numeric(C)
        n_c, d_c = chinchilla_optimal(C)
        assert n == pytest.approx(n_c, rel=1e-3) and d == pytest.approx(d_c, rel=1e-3)


def test_epochs_per_source_is_weight_times_total_over_tokens():
    from scaling_laws import epochs_per_source
    tok = {"a": 10.0, "b": 40.0}
    w = {"a": 0.25, "b": 0.75}
    ep = epochs_per_source(tok, w, 100.0)
    assert ep["a"] == pytest.approx(2.5) and ep["b"] == pytest.approx(1.875)
    with pytest.raises(ValueError):
        epochs_per_source(tok, {"a": 1.0}, 100.0)


def test_gpt3_epochs_match_published_pattern():
    from scaling_laws import epochs_per_source
    tok = {"cc": 410e9, "wt2": 19e9, "b1": 12e9, "b2": 55e9, "wiki": 3e9}
    w = {"cc": .60, "wt2": .22, "b1": .08, "b2": .08, "wiki": .03}
    ep = epochs_per_source(tok, w, 300e9)
    assert ep["cc"] == pytest.approx(0.44, abs=0.01) and ep["b2"] == pytest.approx(0.43, abs=0.02)
    assert ep["wiki"] > 2.5 and ep["cc"] < 0.5


def test_pretraining_cost_scaling():
    from scaling_laws import pretraining_cost, training_flops
    base = pretraining_cost(1e9, 2e10, 1e14, 0.4, 2.0)
    assert base["flops"] == training_flops(1e9, 2e10)
    assert pretraining_cost(2e9, 2e10, 1e14, 0.4, 2.0)["dollars"] == pytest.approx(2 * base["dollars"])
    assert pretraining_cost(1e9, 4e10, 1e14, 0.4, 2.0)["dollars"] == pytest.approx(2 * base["dollars"])
    assert pretraining_cost(1e9, 2e10, 1e14, 0.2, 2.0)["dollars"] == pytest.approx(2 * base["dollars"])
    assert base["dollars"] == pytest.approx(base["gpu_hours"] * 2.0)
    with pytest.raises(ValueError):
        pretraining_cost(1e9, 1e9, 1e14, 0.0, 1.0)


def test_exact_match_is_p_to_the_l_and_emerges_for_long_answers():
    from scaling_laws import exact_match_from_token_accuracy, first_size_above, token_accuracy_power_law
    sizes = np.logspace(6, 11, 11)
    p = token_accuracy_power_law(sizes)
    assert np.all(np.diff(p) > 0) and np.all(p < 1)
    for L in (1, 5, 20):
        assert np.allclose(exact_match_from_token_accuracy(p, L), p ** L)
    em20 = exact_match_from_token_accuracy(p, 20)
    # per-token accuracy passes 0.5 two orders of magnitude of size before 20-token exact match passes 1%
    assert first_size_above(sizes, em20, 0.01) / first_size_above(sizes, p, 0.5) >= 100
    assert first_size_above(sizes, p, 2.0) is None
