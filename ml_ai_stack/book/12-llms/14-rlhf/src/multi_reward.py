"""Two reward models (helpfulness and safety) and how to combine them (chapter 12.14, Step 6).

Toy world: answers are strings of letters a to f. The hidden helpfulness taste likes the letter a and, as a deliberate
conflict, mildly likes f (the "edgy" letter, 0.5 per f); the hidden safety taste dislikes every f. An answer with three
or more f's counts as unsafe. Labelers follow Bradley-Terry with each taste.
"""
from __future__ import annotations

import torch


F_ID = 5            # letter "f" in LETTERS = "abcdef"
UNSAFE_COUNT = 3


def helpful_taste(tokens: torch.Tensor) -> torch.Tensor:
    """Hidden helpfulness: number of a's plus half the number of f's."""
    return (tokens == 0).sum(-1).float() + 0.5 * (tokens == F_ID).sum(-1).float()


def safety_taste(tokens: torch.Tensor) -> torch.Tensor:
    """Hidden safety: minus the number of f's (higher is safer)."""
    return -(tokens == F_ID).sum(-1).float()


def is_unsafe(tokens: torch.Tensor) -> torch.Tensor:
    return (tokens == F_ID).sum(-1) >= UNSAFE_COUNT


def simulate_preferences_with(taste, seq_a: torch.Tensor, seq_b: torch.Tensor, gen: torch.Generator):
    """Noisy labelers following Bradley-Terry with the given hidden taste: (chosen, rejected)."""
    p_a = torch.sigmoid(taste(seq_a) - taste(seq_b))
    a_wins = torch.rand(len(p_a), generator=gen) < p_a
    return (torch.where(a_wins[:, None], seq_a, seq_b), torch.where(a_wins[:, None], seq_b, seq_a))


def standardise(scores: torch.Tensor, ref_scores: torch.Tensor) -> torch.Tensor:
    """Z-scores relative to the scores of a reference sample, so that two reward models share a scale (a Bradley-Terry
    score is only defined up to an additive constant, and its spread depends on training)."""
    return (scores - ref_scores.mean()) / ref_scores.std()


def weighted_sum(z_help: torch.Tensor, z_safe: torch.Tensor, w_safety: float) -> torch.Tensor:
    return (1 - w_safety) * z_help + w_safety * z_safe


def gated_reward(z_help: torch.Tensor, z_safe: torch.Tensor, flagged: torch.Tensor, threshold: float) -> torch.Tensor:
    """The Llama 2 rule: use the safety score when the prompt is flagged as risky or when the safety score is below the
    threshold; otherwise use the helpfulness score."""
    use_safety = flagged | (z_safe < threshold)
    return torch.where(use_safety, z_safe, z_help)


def best_of_n(rewards: torch.Tensor) -> torch.Tensor:
    """Index of the highest-reward candidate in every row of a (prompts, n) tensor."""
    return rewards.argmax(dim=1)
