import math
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from dpo_toy import (TabularSeqPolicy, bradley_terry_loss, dpo_loss, evaluate, fit_reward_table, implicit_margin,  # noqa: E402
                     ipo_loss, make_reward_table, optimal_policy_logprobs, random_reference, response_index,
                     sample_preferences, train_dpo)
import dpo_solutions as sol  # noqa: E402

P, V, L = 2, 3, 3


def test_policy_distribution_is_normalised_and_matches_sampling():
    ref = random_reference(P, V, L, seed=1)
    logp = ref.log_probs_all()
    assert logp.shape == (P, V ** L)
    assert torch.allclose(logp.exp().sum(1), torch.ones(P), atol=1e-5)
    g = torch.Generator().manual_seed(0)
    prompts = torch.zeros(20000, dtype=torch.long)
    idx = response_index(ref.sample(prompts, g), V)
    freq = torch.bincount(idx, minlength=V ** L).float() / 20000
    assert (freq - logp[0].exp()).abs().max() < 0.02


def test_log_prob_equals_enumeration_row():
    ref = random_reference(P, V, L, seed=2)
    resp = ref.all_responses
    direct = ref.log_prob(torch.ones(len(resp), dtype=torch.long), resp)
    assert torch.allclose(direct, ref.log_probs_all()[1])


def test_optimal_policy_maximises_objective_and_inverts_to_reward():
    ref = random_reference(P, V, L, seed=0)
    R = make_reward_table(P, V, L, seed=0)
    rl = ref.log_probs_all().detach()
    beta = 0.5
    opt = optimal_policy_logprobs(rl, R, beta)

    def J(logp):
        p = logp.exp()
        return ((p * R).sum(1) - beta * (p * (logp - rl)).sum(1))
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        other = torch.log_softmax(opt + 0.5 * torch.randn(opt.shape, generator=g), 1)
        assert (J(other) <= J(opt) + 1e-6).all()
    logZ = torch.logsumexp(rl + R / beta, dim=1)
    assert torch.allclose(beta * (opt - rl) + beta * logZ[:, None], R, atol=1e-5)
    assert torch.allclose(J(opt), beta * logZ, atol=1e-5)


def test_dpo_loss_properties():
    torch.manual_seed(0)
    pc, pr, rc, rr = (torch.randn(8) for _ in range(4))
    assert dpo_loss(rc, rr, rc, rr, 0.3).item() == pytest.approx(math.log(2))
    margin = implicit_margin(pc, pr, rc, rr, 0.3)
    assert torch.allclose(dpo_loss(pc, pr, rc, rr, 0.3), torch.nn.functional.softplus(-margin).mean())
    better = dpo_loss(pc + 1.0, pr - 1.0, rc, rr, 0.3)
    assert better < dpo_loss(pc, pr, rc, rr, 0.3)


def test_dpo_gradient_formula():
    torch.manual_seed(1)
    pc, pr = torch.randn(6, requires_grad=True), torch.randn(6, requires_grad=True)
    rc, rr = torch.randn(6), torch.randn(6)
    dpo_loss(pc, pr, rc, rr, 0.2).backward()
    w = torch.sigmoid(-implicit_margin(pc.detach(), pr.detach(), rc, rr, 0.2))
    assert torch.allclose(pc.grad, -0.2 * w / 6, atol=1e-7)
    assert torch.allclose(pr.grad, 0.2 * w / 6, atol=1e-7)


def test_ipo_loss_minimum_at_target_margin():
    beta = 0.25
    target = 1 / (2 * beta)
    zero = torch.zeros(4)
    assert ipo_loss(torch.full((4,), target), zero, zero, zero, beta).item() == pytest.approx(0.0)
    assert ipo_loss(torch.full((4,), target + 1), zero, zero, zero, beta).item() == pytest.approx(1.0)


def test_bradley_terry_loss():
    assert bradley_terry_loss(torch.zeros(3), torch.zeros(3)).item() == pytest.approx(math.log(2))
    assert bradley_terry_loss(torch.tensor([10.0]), torch.tensor([0.0])).item() < 1e-4


def test_preference_labels_follow_bradley_terry():
    ref = random_reference(P, V, L, seed=0)
    R = make_reward_table(P, V, L, seed=0)
    prompts, chosen, rejected = sample_preferences(ref, R, 6000, seed=3)
    delta = R[prompts, response_index(chosen, V)] - R[prompts, response_index(rejected, V)]
    assert (delta > 0).float().mean().item() == pytest.approx(torch.sigmoid(delta.abs()).mean().item(), abs=0.03)
    det = sample_preferences(ref, R, 500, seed=3, noisy=False)
    d2 = R[det[0], response_index(det[1], V)] - R[det[0], response_index(det[2], V)]
    assert (d2 >= 0).all()


def test_dpo_training_approaches_the_exact_optimum():
    ref = random_reference(P, V, L, seed=0)
    R = make_reward_table(P, V, L, seed=0)
    rl = ref.log_probs_all().detach()
    beta = 0.5
    opt = optimal_policy_logprobs(rl, R, beta)
    data = sample_preferences(ref, R, 2500, seed=0)
    start = evaluate(ref, rl, R, opt)
    import copy
    pol = copy.deepcopy(ref)
    train_dpo(pol, ref, data, beta, steps=400)
    end = evaluate(pol, rl, R, opt)
    assert end["kl_to_optimum"] < 0.3 * start["kl_to_optimum"]
    assert end["reward"] > start["reward"] + 0.5


def test_reward_table_ranks_responses():
    ref = random_reference(P, V, L, seed=0)
    R = make_reward_table(P, V, L, seed=0)
    data = sample_preferences(ref, R, 4000, seed=0)
    rm = fit_reward_table(ref, data)
    centred = R - R.mean(1, keepdim=True)
    corr = torch.corrcoef(torch.stack([rm.flatten(), centred.flatten()]))[0, 1]
    assert corr > 0.8


# ---- solutions ----

def test_solution_pair_numbers():
    m, loss, w = sol.pair_numbers(-10.0, -12.0, -11.0, -11.5, 0.1)
    assert m == pytest.approx(0.15)
    assert loss == pytest.approx(-math.log(1 / (1 + math.exp(-0.15))), abs=1e-6)
    assert w == pytest.approx(1 / (1 + math.exp(0.15)), abs=1e-6)


def test_solution_optimal_bandit():
    out = sol.optimal_bandit([0.5, 0.3, 0.2], [0.0, 1.0, 2.0], 1.0)
    assert out["Z"] == pytest.approx(0.5 + 0.3 * math.e + 0.2 * math.e ** 2)
    assert sum(out["star"]) == pytest.approx(1.0)
    assert out["J_star"] > out["J_ref"] and out["J_star"] > out["J_uniform"]
    assert out["J_star"] == pytest.approx(out["beta_logZ"])


def test_solution_shift_invariance():
    torch.manual_seed(0)
    a, b = sol.shift_invariance(torch.randn(3, 6), torch.tensor([5.0, -2.0, 0.3]))
    assert a < 1e-6 and b < 1e-5


def test_solution_bandit_dpo_vs_ipo():
    short = sol.bandit_dpo_ipo(300)
    long = sol.bandit_dpo_ipo(6000)
    assert min(long["dpo"]["margins"]) > min(short["dpo"]["margins"]) + 0.3
    assert long["dpo"]["kl"] > short["dpo"]["kl"]
    assert max(long["ipo"]["margins"]) < 1.0
    assert long["ipo"]["kl"] < long["dpo"]["kl"]


def test_solution_logit_grad_matches_autograd():
    torch.manual_seed(0)
    ref = random_reference(P, V, L, seed=1)
    pol = random_reference(P, V, L, seed=2)
    R = make_reward_table(P, V, L, seed=0)
    data = sample_preferences(ref, R, 200, seed=0)
    prompts, chosen, rejected = data
    loss = dpo_loss(pol.log_prob(prompts, chosen), pol.log_prob(prompts, rejected),
                    ref.log_prob(prompts, chosen).detach(), ref.log_prob(prompts, rejected).detach(), 0.4)
    loss.backward()
    mine = sol.dpo_logit_grad(pol, ref, data, 0.4)
    assert torch.allclose(pol.logits.grad, mine, atol=1e-6)
