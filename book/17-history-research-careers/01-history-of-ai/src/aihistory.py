"""Tools for the history-of-AI chapter (17.1).

A dated timeline you can query, Rosenblatt-style perceptron learning (1958),
and a tiny two-layer network trained by backpropagation (the 1986 point):
a single threshold unit cannot compute XOR, a network with one hidden layer can.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ------------------------------------------------------------------ timeline

@dataclass(frozen=True)
class Event:
    year: int
    what: str
    source: str   # short citation key, expanded in the chapter's References


TIMELINE: list[Event] = [
    Event(1943, "McCulloch and Pitts model neurons as threshold logic units", "McCulloch1943"),
    Event(1950, "Turing proposes the imitation game", "Turing1950"),
    Event(1956, "Dartmouth summer workshop; the term 'artificial intelligence' comes from its proposal", "McCarthy1955"),
    Event(1958, "Rosenblatt publishes the perceptron", "Rosenblatt1958"),
    Event(1966, "Weizenbaum publishes ELIZA", "Weizenbaum1966"),
    Event(1969, "Minsky and Papert publish Perceptrons", "Minsky1969"),
    Event(1973, "Lighthill report on AI research in the UK", "Lighthill1973"),
    Event(1986, "Rumelhart, Hinton and Williams popularise backpropagation", "Rumelhart1986"),
    Event(1989, "LeCun et al. apply convolutional networks to handwritten zip codes", "LeCun1989"),
    Event(1995, "Cortes and Vapnik publish the soft-margin support vector machine", "Cortes1995"),
    Event(1997, "Deep Blue defeats Kasparov", "Campbell2002"),
    Event(1997, "Hochreiter and Schmidhuber publish the LSTM", "Hochreiter1997"),
    Event(1998, "LeCun, Bottou, Bengio and Haffner publish LeNet-5", "LeCun1998"),
    Event(2009, "ImageNet is presented at CVPR", "Deng2009"),
    Event(2012, "AlexNet wins the ImageNet challenge", "Krizhevsky2012"),
    Event(2014, "Goodfellow et al. introduce generative adversarial networks", "Goodfellow2014"),
    Event(2016, "AlphaGo defeats Lee Sedol 4 games to 1", "TechCrunch2016"),
    Event(2017, "Vaswani et al. introduce the Transformer", "Vaswani2017"),
    Event(2018, "BERT and the first GPT model", "Devlin2018"),
    Event(2020, "GPT-3 and neural scaling laws", "Brown2020"),
    Event(2022, "ChatGPT is released on 30 November", "OpenAI2022"),
    Event(2025, "DeepSeek-R1 reports reasoning trained with reinforcement learning", "DeepSeek2025"),
]


def events_between(start: int, end: int) -> list[Event]:
    """Events with start <= year <= end, in chronological order."""
    return [e for e in TIMELINE if start <= e.year <= end]


def events_per_decade(events: list[Event] | None = None) -> dict[int, int]:
    """Number of events in each decade, keyed by the decade's first year (1940, 1950, ...)."""
    counts: dict[int, int] = {}
    for e in (events if events is not None else TIMELINE):
        decade = e.year // 10 * 10
        counts[decade] = counts.get(decade, 0) + 1
    return dict(sorted(counts.items()))


# ----------------------------------------------------------------- perceptron

def perceptron_train(X, y, lr: float = 1.0, max_epochs: int = 100):
    """Rosenblatt-style perceptron learning rule.

    Labels y are 0 or 1. The unit outputs 1 if w.x + b > 0, else 0. For every
    example, w += lr * (y - output) * x and b += lr * (y - output). Returns
    (w, b, mistakes_per_epoch); stops early after an epoch without mistakes.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    w = np.zeros(X.shape[1])
    b = 0.0
    history: list[int] = []
    for _ in range(max_epochs):
        mistakes = 0
        for xi, yi in zip(X, y):
            out = int(w @ xi + b > 0)
            err = yi - out
            if err != 0:
                w = w + lr * err * xi
                b = b + lr * err
                mistakes += 1
        history.append(mistakes)
        if mistakes == 0:
            break
    return w, b, history


def perceptron_predict(w, b, X):
    """0/1 predictions of a trained threshold unit."""
    return (np.asarray(X, dtype=float) @ w + b > 0).astype(int)


# ------------------------------------------------------- two-layer network

def train_two_layer(X, y, hidden: int = 4, lr: float = 0.5, steps: int = 5000, seed: int = 0):
    """Train a 1-hidden-layer tanh network with a sigmoid output by backprop.

    Full-batch gradient descent on cross-entropy. Returns the parameters
    (W1, b1, W2, b2) as a tuple.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    W1 = rng.normal(scale=1.0, size=(X.shape[1], hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(scale=1.0, size=(hidden, 1))
    b2 = np.zeros(1)
    n = len(X)
    for _ in range(steps):
        h = np.tanh(X @ W1 + b1)
        p = 1.0 / (1.0 + np.exp(-(h @ W2 + b2)))
        d_out = (p - y) / n                      # dL/d(output logit)
        gW2 = h.T @ d_out
        gb2 = d_out.sum(axis=0)
        d_h = (d_out @ W2.T) * (1.0 - h ** 2)    # back through tanh
        gW1 = X.T @ d_h
        gb1 = d_h.sum(axis=0)
        W1 -= lr * gW1
        b1 -= lr * gb1
        W2 -= lr * gW2
        b2 -= lr * gb2
    return W1, b1, W2, b2


def two_layer_predict(params, X):
    """0/1 predictions of a network from train_two_layer."""
    W1, b1, W2, b2 = params
    h = np.tanh(np.asarray(X, dtype=float) @ W1 + b1)
    return ((h @ W2 + b2) > 0).astype(int).ravel()
