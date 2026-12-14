"""RLHF on a toy task: a Bradley-Terry reward model and PPO with a KL penalty (chapter 12.14).

The "language" is strings of L letters from a-f. Every sequence starts with a
BOS token that is never generated. Hidden "human" taste: more letter a is
better. The policy and the frozen reference are tiny GPTs.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

LETTERS = "abcdef"
N_LETTERS = len(LETTERS)
BOS = N_LETTERS          # id 6
VOCAB = N_LETTERS + 1
SEQ_LEN = 8


def decode(tokens) -> str:
    return "".join(LETTERS[int(t)] for t in tokens)


def true_reward(tokens: torch.Tensor) -> torch.Tensor:
    """The hidden preference the labelers follow: number of a's in each row."""
    return (tokens == 0).sum(-1).float()


def with_bos(tokens: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.full((tokens.shape[0], 1), BOS, dtype=torch.long), tokens], dim=1)


def letter_logits(policy, prefix: torch.Tensor) -> torch.Tensor:
    """Logits over the letters only (BOS can never be generated)."""
    return policy(prefix)[..., :N_LETTERS]


@torch.no_grad()
def sample_sequences(policy, n: int, gen: torch.Generator, length: int = SEQ_LEN) -> torch.Tensor:
    """n sequences of `length` letters sampled from the policy, shape (n, length)."""
    ids = torch.full((n, 1), BOS, dtype=torch.long)
    for _ in range(length):
        probs = letter_logits(policy, ids)[:, -1].softmax(-1)
        ids = torch.cat([ids, torch.multinomial(probs, 1, generator=gen)], dim=1)
    return ids[:, 1:]


def sequence_logprobs(policy, tokens: torch.Tensor) -> torch.Tensor:
    """log pi(y_t | y_<t) for every position, shape (n, length). Differentiable."""
    logits = letter_logits(policy, with_bos(tokens)[:, :-1])
    return torch.log_softmax(logits, -1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def train_reference(model, steps: int, gen: torch.Generator, batch_size: int = 64, lr: float = 3e-3) -> None:
    """'Pretrain + SFT' stand-in: fit the model to uniformly random letter strings."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        tokens = torch.randint(0, N_LETTERS, (batch_size, SEQ_LEN), generator=gen)
        loss = -sequence_logprobs(model, tokens).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


# ---------------------------------------------------------------- reward model

def simulate_preferences(seq_a: torch.Tensor, seq_b: torch.Tensor, gen: torch.Generator):
    """Noisy labelers: prefer a over b with probability sigmoid(r(a) - r(b)).

    Returns (chosen, rejected) tensors of the same shape as the inputs.
    """
    p_a = torch.sigmoid(true_reward(seq_a) - true_reward(seq_b))
    a_wins = torch.rand(len(p_a), generator=gen) < p_a
    chosen = torch.where(a_wins[:, None], seq_a, seq_b)
    rejected = torch.where(a_wins[:, None], seq_b, seq_a)
    return chosen, rejected


def reward_scores(rm, tokens: torch.Tensor) -> torch.Tensor:
    """Scalar reward per sequence: the reward model's output at the last position."""
    return rm(with_bos(tokens))[:, -1, 0]


def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """-log sigmoid(r_chosen - r_rejected), averaged over pairs."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def train_reward_model(rm, chosen: torch.Tensor, rejected: torch.Tensor, steps: int,
                       gen: torch.Generator, batch_size: int = 64, lr: float = 3e-3) -> list[float]:
    opt = torch.optim.AdamW(rm.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(chosen), (batch_size,), generator=gen)
        loss = bradley_terry_loss(reward_scores(rm, chosen[idx]), reward_scores(rm, rejected[idx]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    rm.eval()
    return losses


# ------------------------------------------------------------------------- PPO

def gae(rewards: torch.Tensor, values: torch.Tensor, gamma: float = 1.0, lam: float = 0.95):
    """Generalised advantage estimation over (n, T) rewards and values.

    values[:, t] estimates the return from the state before token t; the
    episode ends after the last token, so the value after it is 0.
    Returns (advantages, returns) with returns = advantages + values.
    """
    n, T = rewards.shape
    adv = torch.zeros_like(rewards)
    running = torch.zeros(n)
    for t in reversed(range(T)):
        next_v = values[:, t + 1] if t + 1 < T else torch.zeros(n)
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        running = delta + gamma * lam * running
        adv[:, t] = running
    return adv, adv + values


def ppo_clip_loss(new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor,
                  clip: float = 0.2) -> torch.Tensor:
    """Negative clipped surrogate: -mean(min(ratio * A, clip(ratio, 1-eps, 1+eps) * A))."""
    ratio = torch.exp(new_logp - old_logp)
    return -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()


def per_token_rewards(score: torch.Tensor, logp: torch.Tensor, ref_logp: torch.Tensor,
                      beta: float) -> torch.Tensor:
    """r_t = -beta * (log pi - log pi_ref) at every token, plus the reward-model score at the last."""
    r = -beta * (logp - ref_logp)
    r[:, -1] += score
    return r


def ppo_rlhf(policy, ref, score_fn, value, iters: int, beta: float, gen: torch.Generator,
             batch_size: int = 64, epochs: int = 4, lr: float = 1e-3, clip: float = 0.2,
             lam: float = 0.95) -> dict[str, list[float]]:
    """PPO on score_fn(tokens) (a reward model) with a per-token KL penalty to the frozen reference.

    Returns per-iteration means of the reward-model score, the true reward,
    and the sampled KL estimate sum_t (log pi - log pi_ref).
    """
    opt = torch.optim.Adam(list(policy.parameters()) + list(value.parameters()), lr=lr)
    hist: dict[str, list[float]] = {"rm_score": [], "true_reward": [], "kl": []}
    for _ in range(iters):
        policy.eval()
        tokens = sample_sequences(policy, batch_size, gen)
        with torch.no_grad():
            old_logp = sequence_logprobs(policy, tokens)
            ref_logp = sequence_logprobs(ref, tokens)
            score = score_fn(tokens)
            rewards = per_token_rewards(score, old_logp, ref_logp, beta)
            old_values = value(with_bos(tokens)[:, :-1])[..., 0]
            adv, returns = gae(rewards, old_values, gamma=1.0, lam=lam)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        hist["rm_score"].append(score.mean().item())
        hist["true_reward"].append(true_reward(tokens).mean().item())
        hist["kl"].append((old_logp - ref_logp).sum(-1).mean().item())
        policy.train()
        for _ in range(epochs):
            new_logp = sequence_logprobs(policy, tokens)
            v = value(with_bos(tokens)[:, :-1])[..., 0]
            loss = ppo_clip_loss(new_logp, old_logp, adv, clip) + 0.5 * F.mse_loss(v, returns)
            opt.zero_grad()
            loss.backward()
            opt.step()
    policy.eval()
    return hist


def optimal_kl_policy(ref_probs: torch.Tensor, reward: torch.Tensor, beta: float) -> torch.Tensor:
    """argmax_pi E_pi[r] - beta KL(pi || pi_ref) over a finite set: pi* ∝ pi_ref exp(r / beta)."""
    logits = torch.log(ref_probs) + reward / beta
    return torch.softmax(logits, -1)


def clone_frozen(model):
    """A frozen copy (the reference policy)."""
    ref = copy.deepcopy(model)
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref.eval()
