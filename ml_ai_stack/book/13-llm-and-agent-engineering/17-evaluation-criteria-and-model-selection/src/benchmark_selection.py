"""Benchmarks you did not write: correlation, saturation, multiple choice versus generation, contamination
(chapter 13.17, Step 1)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

_EVAL = Path(__file__).resolve().parents[3] / "12-llms" / "19-evaluating-llms" / "src"
if str(_EVAL) not in sys.path:
    sys.path.append(str(_EVAL))
from mc_scoring import (GPT, CharTokenizer, GPTConfig, continuation_logprob, evaluate_mc, facts_corpus,  # noqa: E402
                        make_items, train_gpt)

BENCHMARKS = ["reading", "reading_v2", "reading_v3", "reading_v4", "summaries", "logic", "math", "code"]
# loadings on two latent abilities (language, reasoning). The four reading benchmarks are near-copies of one suite.
LOADINGS = np.array([[1.0, 0.0]] * 4 + [[0.9, 0.1], [0.1, 1.0], [0.0, 1.0], [0.2, 0.9]])


def simulate_scores(n_models: int = 20, noise: float = 0.6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Scores of n_models on the 8 benchmarks, each a loading-weighted sum of two latent abilities plus noise. The four
    reading benchmarks share most of their noise, so they are almost the same measurement. Returns (scores, abilities)."""
    rng = np.random.default_rng(seed)
    ability = rng.standard_normal((n_models, 2))
    base = ability @ LOADINGS.T
    eps = rng.standard_normal(base.shape) * noise
    shared = rng.standard_normal(n_models) * noise
    for j in range(4):
        eps[:, j] = 0.97 * shared + 0.25 * eps[:, j]
    return base + eps, ability


def corr_matrix(scores: np.ndarray) -> np.ndarray:
    return np.corrcoef(scores, rowvar=False)


def greedy_subset(corr: np.ndarray, max_abs_corr: float = 0.9) -> list[int]:
    """Walk the benchmarks in order and keep one only if its absolute correlation with every kept one is below the
    cutoff: the later of two near-duplicates is dropped."""
    kept: list[int] = []
    for j in range(corr.shape[0]):
        if all(abs(corr[j, i]) < max_abs_corr for i in kept):
            kept.append(j)
    return kept


def average_tracks(scores: np.ndarray, ability: np.ndarray, columns: list[int]) -> tuple[float, float]:
    """Correlation of the plain average of the chosen benchmarks with each latent ability."""
    avg = scores[:, columns].mean(1)
    return float(np.corrcoef(avg, ability[:, 0])[0, 1]), float(np.corrcoef(avg, ability[:, 1])[0, 1])


def saturation_table(difficulty: float = 0.0, ceiling: float = 0.98, years: int = 5, step: float = 0.8) -> list[tuple[int, float, float]]:
    """Each year the abilities of the five strongest models rise by `step`. Returns (year, best score, spread between
    the best and the fifth best) on a benchmark whose score is ceiling * logistic(ability - difficulty)."""
    base = [1.0, 0.8, 0.6, 0.4, 0.2]
    rows = []
    for y in range(years + 1):
        sc = sorted((ceiling / (1 + math.exp(-(a + step * y - difficulty))) for a in base), reverse=True)
        rows.append((y, sc[0], sc[0] - sc[-1]))
    return rows


def greedy_decode(model: GPT, tok: CharTokenizer, prompt: str, stop: str = ".", max_new: int = 16) -> str:
    """Greedy continuation of the prompt up to and including the first `stop` character."""
    model.eval()
    ids = tok.encode(prompt)
    out = ""
    with torch.no_grad():
        for _ in range(max_new):
            nxt = int(model(torch.tensor([ids]))[0][0, -1].argmax())
            ch = tok.decode([nxt])
            out += ch
            ids.append(nxt)
            if ch == stop:
                break
    return out


def mc_vs_generation(steps: int = 160, n_items: int = 100, seed: int = 0) -> dict[str, float]:
    """Train the 12.19 fact GPT briefly, then score the same questions two ways: as a four-way multiple choice by
    log-likelihood, and by letting the model generate the answer (exact match)."""
    text = facts_corpus()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text))
    torch.manual_seed(seed)
    gpt = GPT(GPTConfig(vocab_size=tok.vocab_size, context_length=64, d_model=64, n_heads=4, n_layers=2))
    train_gpt(gpt, data, steps=steps)
    items = make_items(n_items, seed=1)
    mc = evaluate_mc(lambda p, c: continuation_logprob(gpt, tok, p, c), items)
    gen = float(np.mean([greedy_decode(gpt, tok, p) == ch[g] for p, ch, g in items]))
    return {"mc_acc_norm": mc["acc_norm"], "generation": gen}


def clean_subset_report(correct: list[bool], contaminated: list[bool]) -> dict[str, float]:
    """Accuracy on everything, on the clean items only and on the contaminated items only."""
    def acc(mask):
        sel = [c for c, m in zip(correct, mask) if m]
        return sum(sel) / len(sel) if sel else float("nan")
    return {"all": acc([True] * len(correct)), "clean": acc([not c for c in contaminated]), "contaminated": acc(contaminated)}
