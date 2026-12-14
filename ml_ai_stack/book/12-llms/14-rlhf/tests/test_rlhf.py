import copy
import math

import pytest
import torch

from rlhf import (BOS, SEQ_LEN, VOCAB, bradley_terry_loss, clone_frozen, gae, optimal_kl_policy,
                  per_token_rewards, ppo_clip_loss, ppo_rlhf, reward_scores, sample_sequences,
                  sequence_logprobs, simulate_preferences, train_reference, train_reward_model,
                  true_reward)
from rlhf_gpt import GPTConfig, TinyGPT
from rlhf_solutions import discounted_returns, kl_estimators, label_noise_ceiling

CFG = dict(vocab_size=VOCAB, block_size=SEQ_LEN + 1, n_layer=1, n_head=2, d_model=32)


def test_bradley_terry_loss_and_gradient():
    rc = torch.tensor([2.0, -1.0], requires_grad=True)
    rr = torch.tensor([0.5, 1.0], requires_grad=True)
    loss = bradley_terry_loss(rc, rr)
    expected = -(math.log(1 / (1 + math.exp(-1.5))) + math.log(1 / (1 + math.exp(2.0)))) / 2
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert torch.all(rc.grad < 0) and torch.all(rr.grad > 0)      # descent raises chosen, lowers rejected
    torch.testing.assert_close(rc.grad, -rr.grad)
    assert bradley_terry_loss(rc + 10, rr + 10).item() == pytest.approx(loss.item())


def test_optimal_kl_policy_matches_gradient_ascent():
    ref = torch.tensor([0.5, 0.25, 0.15, 0.1])
    r = torch.tensor([1.0, -0.5, 2.0, 0.0])
    beta = 0.7
    theta = torch.log(ref).clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=0.05)
    for _ in range(3000):
        p = theta.softmax(-1)
        obj = (p * r).sum() - beta * (p * (p / ref).log()).sum()
        opt.zero_grad()
        (-obj).backward()
        opt.step()
    torch.testing.assert_close(theta.softmax(-1).detach(), optimal_kl_policy(ref, r, beta), atol=1e-4, rtol=0)


def test_gae_against_brute_force():
    torch.manual_seed(0)
    rew, val = torch.randn(3, 5), torch.randn(3, 5)
    gamma, lam = 0.9, 0.8
    adv, ret = gae(rew, val, gamma, lam)
    next_v = torch.cat([val[:, 1:], torch.zeros(3, 1)], 1)
    delta = rew + gamma * next_v - val
    for t in range(5):
        brute = sum((gamma * lam) ** k * delta[:, t + k] for k in range(5 - t))
        torch.testing.assert_close(adv[:, t], brute)
    torch.testing.assert_close(ret, adv + val)
    # extremes (exercise 3)
    torch.testing.assert_close(gae(rew, val, gamma, 1.0)[0], discounted_returns(rew, gamma) - val)
    torch.testing.assert_close(gae(rew, val, gamma, 0.0)[0], delta)


def test_ppo_clip_loss_values_and_zero_gradient_outside_clip():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.5, 0.5, 1.1, 0.9])).requires_grad_(True)
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
    loss = ppo_clip_loss(new, old, adv, clip=0.2)
    # min(1.5, 1.2)=1.2 ; min(-0.5, -0.8)=-0.8 ; min(1.1,1.1)=1.1 ; min(-0.9,-0.9)=-0.9
    assert loss.item() == pytest.approx(-(1.2 - 0.8 + 1.1 - 0.9) / 4)
    loss.backward()
    assert new.grad[0] == 0 and new.grad[1] == 0     # clipped: no push further
    assert new.grad[2] != 0 and new.grad[3] != 0


def test_per_token_rewards():
    lp, ref = torch.tensor([[-1.0, -2.0]]), torch.tensor([[-1.5, -1.0]])
    r = per_token_rewards(torch.tensor([3.0]), lp, ref, beta=0.1)
    torch.testing.assert_close(r, torch.tensor([[-0.05, 0.1 + 3.0]]))


def test_sampling_and_logprobs_are_consistent():
    torch.manual_seed(0)
    pol = TinyGPT(GPTConfig(**CFG))
    gen = torch.Generator().manual_seed(1)
    toks = sample_sequences(pol, 50, gen)
    assert toks.shape == (50, SEQ_LEN) and int(toks.max()) < BOS
    lp = sequence_logprobs(pol, toks)
    assert torch.all(lp <= 0)
    # probabilities of all 6 continuations of the first position sum to 1
    first = torch.stack([sequence_logprobs(pol, torch.full((1, SEQ_LEN), a))[0, 0] for a in range(6)])
    assert first.exp().sum().item() == pytest.approx(1.0, abs=1e-5)


def test_simulated_preferences_follow_bradley_terry():
    gen = torch.Generator().manual_seed(0)
    a = torch.zeros(20000, SEQ_LEN, dtype=torch.long)
    a[:, 1:] = 1                                   # one 'a'
    b = torch.ones(20000, SEQ_LEN, dtype=torch.long)   # no 'a'
    ch, _ = simulate_preferences(a, b, gen)
    frac = (true_reward(ch) == 1).float().mean().item()
    assert frac == pytest.approx(1 / (1 + math.exp(-1)), abs=0.01)
    assert label_noise_ceiling(torch.ones(5)) == pytest.approx(1 / (1 + math.exp(-1)))


def test_reward_model_learns_and_ppo_improves_true_reward():
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    sft = TinyGPT(GPTConfig(**CFG))
    train_reference(sft, 150, gen)
    A, B = sample_sequences(sft, 2000, gen), sample_sequences(sft, 2000, gen)
    ch, rj = simulate_preferences(A, B, gen)
    rm = TinyGPT(GPTConfig(**CFG, out_dim=1))
    train_reward_model(rm, ch, rj, 250, gen)
    with torch.no_grad():
        probes = torch.stack([torch.tensor([0] * k + [1] * (SEQ_LEN - k)) for k in range(4)])
        s = reward_scores(rm, probes)
    assert torch.all(s[1:] > s[:-1])               # more a's, higher score
    policy, ref = copy.deepcopy(sft), clone_frozen(sft)
    hist = ppo_rlhf(policy, ref, lambda t: reward_scores(rm, t), TinyGPT(GPTConfig(**CFG, out_dim=1)),
                    iters=30, beta=0.2, gen=gen, lr=3e-3)
    assert sum(hist["true_reward"][-5:]) / 5 > hist["true_reward"][0] + 1.0
    assert hist["kl"][-1] > 0


def test_kl_estimators_unbiased_and_k3_nonnegative():
    p = torch.tensor([0.5, 0.3, 0.2])
    q = torch.tensor([0.2, 0.3, 0.5])
    exact = (p * (p / q).log()).sum().item()
    gen = torch.Generator().manual_seed(0)
    x = torch.multinomial(p, 200_000, replacement=True, generator=gen)
    k1, k3 = kl_estimators(p.log()[x], q.log()[x])
    assert k1.mean().item() == pytest.approx(exact, abs=0.01)
    assert k3.mean().item() == pytest.approx(exact, abs=0.01)
    assert torch.all(k3 >= 0) and torch.any(k1 < 0)


# ---------------------------------------------------------------- two reward models (Step 6)

def test_two_tastes_conflict_on_the_letter_f():
    import torch
    from multi_reward import helpful_taste, is_unsafe, safety_taste
    plain = torch.tensor([[0, 0, 1, 2, 3, 4, 1, 2]])
    edgy = torch.tensor([[5, 5, 5, 1, 2, 3, 4, 1]])
    assert helpful_taste(plain).item() == 2.0 and helpful_taste(edgy).item() == 1.5
    assert safety_taste(plain).item() == 0.0 and safety_taste(edgy).item() == -3.0
    assert not is_unsafe(plain).item() and is_unsafe(edgy).item()
    assert helpful_taste(torch.tensor([[5, 5, 5, 5, 5, 5, 5, 5]])).item() == 4.0       # f raises helpfulness


def test_gate_picks_safety_for_flagged_prompts_or_low_safety_scores():
    import torch
    from multi_reward import gated_reward
    z_h = torch.tensor([1.0, 2.0, 3.0, 4.0])
    z_s = torch.tensor([0.5, -2.0, 0.5, -2.0])
    flagged = torch.tensor([False, False, True, True])
    out = gated_reward(z_h, z_s, flagged, threshold=-1.0)
    assert out.tolist() == [1.0, -2.0, 0.5, -2.0]       # [ok -> helpfulness, low safety -> safety, flagged -> safety, both -> safety]
    assert gated_reward(z_h, z_s, torch.zeros(4, dtype=torch.bool), threshold=-5.0).tolist() == z_h.tolist()


def test_weighted_sum_endpoints_and_standardise():
    import torch
    from multi_reward import standardise, weighted_sum
    z_h, z_s = torch.randn(10), torch.randn(10)
    assert torch.allclose(weighted_sum(z_h, z_s, 0.0), z_h) and torch.allclose(weighted_sum(z_h, z_s, 1.0), z_s)
    z = standardise(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0]))
    assert z.mean().abs() < 1e-6 and z.std().item() == pytest.approx(1.0)


def test_best_of_n_picks_the_argmax_and_preferences_follow_the_taste():
    import torch
    from multi_reward import best_of_n, helpful_taste, simulate_preferences_with
    assert best_of_n(torch.tensor([[0.1, 0.9, 0.3], [2.0, 1.0, 0.0]])).tolist() == [1, 0]
    g = torch.Generator().manual_seed(0)
    a = torch.randint(0, 6, (4000, 8), generator=g)
    b = torch.randint(0, 6, (4000, 8), generator=g)
    chosen, rejected = simulate_preferences_with(helpful_taste, a, b, g)
    assert (helpful_taste(chosen) >= helpful_taste(rejected)).float().mean() > 0.6
