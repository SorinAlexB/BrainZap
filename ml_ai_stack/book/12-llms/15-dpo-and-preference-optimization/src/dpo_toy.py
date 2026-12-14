"""DPO and a reward-model + policy-gradient baseline on a tiny exactly solvable policy, chapter 12.15.

The policy writes a response of L tokens from a vocabulary of V tokens, one token at a time,
given one of P prompts. Its distribution is a full table of logits, one row per (prompt, prefix),
so every response distribution is representable and everything can be computed exactly by
enumerating all V**L responses.
"""
from __future__ import annotations

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F


class TabularSeqPolicy(nn.Module):
    """Autoregressive policy pi(y | x) over responses y = (y_1..y_L), table of logits per (prompt, prefix)."""

    def __init__(self, n_prompts: int, vocab: int, length: int, init: torch.Tensor | None = None):
        super().__init__()
        self.P, self.V, self.L = n_prompts, vocab, length
        self.n_prefix = sum(vocab ** k for k in range(length))                # prefixes of length 0..L-1
        start = torch.zeros(n_prompts, self.n_prefix, vocab) if init is None else init.clone()
        self.logits = nn.Parameter(start)
        self.register_buffer("_all", torch.tensor(list(itertools.product(range(vocab), repeat=length))))

    def prefix_index(self, responses: torch.Tensor, k: int) -> torch.Tensor:
        """Row of the table for the prefix y_1..y_k of each response (k = 0 is the empty prefix)."""
        idx = torch.zeros(responses.shape[0], dtype=torch.long)
        for j in range(k):
            idx = idx * self.V + responses[:, j]
        return idx + sum(self.V ** j for j in range(k))

    def log_prob(self, prompts: torch.Tensor, responses: torch.Tensor) -> torch.Tensor:
        """log pi(y | x) = sum over positions of the log-softmax of the table row. Shape (N,)."""
        total = torch.zeros(len(prompts))
        for k in range(self.L):
            row = self.logits[prompts, self.prefix_index(responses, k)]          # (N, V)
            total = total + F.log_softmax(row, dim=-1).gather(1, responses[:, k:k + 1]).squeeze(1)
        return total

    @property
    def all_responses(self) -> torch.Tensor:
        return self._all

    def log_probs_all(self) -> torch.Tensor:
        """(P, V**L) matrix of log pi(y | x) for every prompt and every response."""
        n = self._all.shape[0]
        return torch.stack([self.log_prob(torch.full((n,), p), self._all) for p in range(self.P)])

    @torch.no_grad()
    def sample(self, prompts: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        out = torch.zeros(len(prompts), self.L, dtype=torch.long)
        for k in range(self.L):
            row = self.logits[prompts, self.prefix_index(out, k)]
            out[:, k] = torch.multinomial(F.softmax(row, dim=-1), 1, generator=generator).squeeze(1)
        return out


def make_reward_table(n_prompts: int, vocab: int, length: int, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    """A true reward r*(x, y) for every prompt and response: per-position token scores plus a bonus for
    adjacent equal tokens, so that the reward is not a function of single tokens alone. Shape (P, V**L)."""
    g = torch.Generator().manual_seed(seed)
    score = torch.randn(n_prompts, length, vocab, generator=g)
    resp = torch.tensor(list(itertools.product(range(vocab), repeat=length)))
    r = torch.zeros(n_prompts, len(resp))
    for p in range(n_prompts):
        for k in range(length):
            r[p] += score[p, k, resp[:, k]]
        for k in range(length - 1):
            r[p] += 0.8 * (resp[:, k] == resp[:, k + 1]).float()
    return scale * r


def response_index(responses: torch.Tensor, vocab: int) -> torch.Tensor:
    """Position of each response in the enumeration order of `all_responses` (itertools.product order)."""
    idx = torch.zeros(responses.shape[0], dtype=torch.long)
    for j in range(responses.shape[1]):
        idx = idx * vocab + responses[:, j]
    return idx


def optimal_policy_logprobs(ref_logp: torch.Tensor, reward: torch.Tensor, beta: float) -> torch.Tensor:
    """pi*(y|x) = pi_ref(y|x) exp(r(x,y)/beta) / Z(x), as log-probabilities, shape (P, V**L)."""
    return torch.log_softmax(ref_logp + reward / beta, dim=1)


def sample_preferences(ref: TabularSeqPolicy, reward: torch.Tensor, n_pairs: int, seed: int = 0,
                       noisy: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw prompts, two responses from `ref` for each, and label the winner with the Bradley-Terry model
    P(a beats b) = sigmoid(r(a) - r(b)); with noisy=False the higher reward always wins.
    Returns prompts (N,), chosen (N, L), rejected (N, L)."""
    g = torch.Generator().manual_seed(seed)
    prompts = torch.randint(0, ref.P, (n_pairs,), generator=g)
    a, b = ref.sample(prompts, g), ref.sample(prompts, g)
    ra = reward[prompts, response_index(a, ref.V)]
    rb = reward[prompts, response_index(b, ref.V)]
    p_a = torch.sigmoid(ra - rb) if noisy else (ra > rb).float()
    a_wins = torch.rand(n_pairs, generator=g) < p_a
    chosen = torch.where(a_wins[:, None], a, b)
    rejected = torch.where(a_wins[:, None], b, a)
    return prompts, chosen, rejected


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------


def implicit_margin(policy_c: torch.Tensor, policy_r: torch.Tensor, ref_c: torch.Tensor, ref_r: torch.Tensor,
                    beta: float) -> torch.Tensor:
    """beta * [ log(pi(y_c)/pi_ref(y_c)) - log(pi(y_r)/pi_ref(y_r)) ], the implicit-reward margin."""
    return beta * ((policy_c - ref_c) - (policy_r - ref_r))


def dpo_loss(policy_c: torch.Tensor, policy_r: torch.Tensor, ref_c: torch.Tensor, ref_r: torch.Tensor,
             beta: float) -> torch.Tensor:
    """DPO loss: mean of -log sigmoid(margin) over the pairs (Rafailov et al. 2023, equation 7)."""
    return -F.logsigmoid(implicit_margin(policy_c, policy_r, ref_c, ref_r, beta)).mean()


def ipo_loss(policy_c: torch.Tensor, policy_r: torch.Tensor, ref_c: torch.Tensor, ref_r: torch.Tensor,
             beta: float) -> torch.Tensor:
    """IPO loss (Azar et al. 2023): squared distance of the log-ratio margin h from 1/(2*beta)."""
    h = (policy_c - ref_c) - (policy_r - ref_r)
    return ((h - 1.0 / (2.0 * beta)) ** 2).mean()


def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """Reward-model loss: -log sigmoid(r(chosen) - r(rejected)), mean over pairs."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


# ----------------------------------------------------------------------------
# Exact evaluation
# ----------------------------------------------------------------------------


@torch.no_grad()
def evaluate(policy: TabularSeqPolicy, ref_logp: torch.Tensor, reward: torch.Tensor, opt_logp: torch.Tensor) -> dict:
    """Exact metrics, averaged over prompts: expected true reward, KL(pi || ref), KL(pi* || pi), and the
    probability mass of the 10 best responses."""
    logp = policy.log_probs_all()
    p = logp.exp()
    exp_reward = (p * reward).sum(1).mean().item()
    kl_ref = (p * (logp - ref_logp)).sum(1).mean().item()
    kl_opt = (opt_logp.exp() * (opt_logp - logp)).sum(1).mean().item()
    return {"reward": exp_reward, "kl_ref": kl_ref, "kl_to_optimum": kl_opt}


def train_dpo(policy: TabularSeqPolicy, ref: TabularSeqPolicy, data, beta: float, steps: int, lr: float = 0.05,
              batch: int = 128, loss_fn=dpo_loss, seed: int = 0) -> list[float]:
    """Minimise a pairwise preference loss on (prompts, chosen, rejected) with Adam. Returns the loss history."""
    prompts, chosen, rejected = data
    with torch.no_grad():
        ref_c, ref_r = ref.log_prob(prompts, chosen), ref.log_prob(prompts, rejected)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for _ in range(steps):
        ix = torch.randint(0, len(prompts), (batch,), generator=g)
        loss = loss_fn(policy.log_prob(prompts[ix], chosen[ix]), policy.log_prob(prompts[ix], rejected[ix]),
                       ref_c[ix], ref_r[ix], beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return hist


def fit_reward_table(ref: TabularSeqPolicy, data, steps: int = 300, lr: float = 0.1, l2: float = 1e-3) -> torch.Tensor:
    """Bradley-Terry reward model with one free number per (prompt, response): same expressiveness as the
    implicit reward of the policy. Returns the (P, V**L) table, shifted to mean 0 per prompt."""
    prompts, chosen, rejected = data
    ci, ri = response_index(chosen, ref.V), response_index(rejected, ref.V)
    table = nn.Parameter(torch.zeros(ref.P, ref.V ** ref.L))
    opt = torch.optim.Adam([table], lr=lr)
    for _ in range(steps):
        loss = bradley_terry_loss(table[prompts, ci], table[prompts, ri]) + l2 * (table ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (table - table.mean(1, keepdim=True)).detach()


def train_reinforce_kl(policy: TabularSeqPolicy, ref: TabularSeqPolicy, reward_table: torch.Tensor, beta: float,
                       steps: int, lr: float = 0.05, samples: int = 256, seed: int = 0) -> list[float]:
    """Policy-gradient stage of RLHF: maximise E[ r_hat(x,y) - beta * log(pi(y|x)/pi_ref(y|x)) ] with REINFORCE
    and a mean baseline. Samples come from the current policy. Returns the mean shaped reward per step."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        prompts = torch.randint(0, policy.P, (samples,), generator=g)
        y = policy.sample(prompts, g)
        logp = policy.log_prob(prompts, y)
        with torch.no_grad():
            shaped = reward_table[prompts, response_index(y, policy.V)] - beta * (logp - ref.log_prob(prompts, y))
            adv = shaped - shaped.mean()
        loss = -(adv * logp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(shaped.mean().item())
    return hist


def random_reference(n_prompts: int, vocab: int, length: int, seed: int = 0, scale: float = 0.7) -> TabularSeqPolicy:
    """A reference policy with random (non-uniform) logits: stands in for the SFT model."""
    g = torch.Generator().manual_seed(seed)
    n_prefix = sum(vocab ** k for k in range(length))
    return TabularSeqPolicy(n_prompts, vocab, length, init=scale * torch.randn(n_prompts, n_prefix, vocab, generator=g))
