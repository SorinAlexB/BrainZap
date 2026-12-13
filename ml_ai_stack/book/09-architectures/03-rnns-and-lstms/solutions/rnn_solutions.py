"""Reference solutions for the chapter 9.3 exercises.

Exercise 2 (written part). Within one LSTM step, c' = f * c + i * g, and the gates f, i, g
are computed from x and h only, not from c. So the Jacobian of c' with respect to c is
exactly diag(f). Across many steps, the direct path multiplies these diagonals, so the
gradient along the cell state survives as long as the forget gates stay close to 1.
In a vanilla RNN the same Jacobian is diag(1 - h'^2) W_hh, a full matrix that repeated
multiplication shrinks or blows up.

Exercise 1 (written part). The LSTM stacks four gate blocks (i, f, g, o), each with its own
W_ih, W_hh and two biases, exactly the shapes of one RNN's weights; the GRU stacks three.

Exercise 4 (written part). Scaling every gradient by one common factor keeps the direction
of the full gradient vector and only shortens the step. Clipping each tensor separately
would change the direction.

Exercise 5 (numbers). 0.9^t < 1e-3 first at t = 66 (0.9^66 = 9.6e-4), and 1.1^t > 1e3 first
at t = 73 (1.1^73 = 1.05e3): within a few dozen steps either way.
"""
from __future__ import annotations

import numpy as np
import torch

from rnn_cells import run_rnn


def recurrent_params(kind: str, input_size: int, hidden: int) -> int:
    """Parameters of one PyTorch recurrent layer (two bias vectors, as PyTorch uses)."""
    gates = {"rnn": 1, "gru": 3, "lstm": 4}[kind]
    return gates * (hidden * input_size + hidden * hidden + 2 * hidden)


def lstm_cell_state_jacobian(x, h, c, W_ih, W_hh, b_ih, b_hh) -> tuple[np.ndarray, np.ndarray]:
    """For a batch of one: (autograd Jacobian of c' w.r.t. c, the forget gate f)."""
    t = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    x, h, W_ih, W_hh, b_ih, b_hh = map(t, (x, h, W_ih, W_hh, b_ih, b_hh))

    def next_c(c_prev):
        a = x @ W_ih.T + b_ih + h @ W_hh.T + b_hh
        i, f, g, _ = a.chunk(4, dim=1)
        return torch.sigmoid(f) * c_prev + torch.sigmoid(i) * torch.tanh(g)

    jac = torch.autograd.functional.jacobian(next_c, t(c))[0, :, 0, :]
    f = torch.sigmoid((x @ W_ih.T + b_ih + h @ W_hh.T + b_hh).chunk(4, dim=1)[1])[0]
    return jac.numpy(), f.numpy()


def bidirectional_rnn(xs, h0_fwd, h0_bwd, params_fwd, params_bwd) -> np.ndarray:
    """Run one RNN left to right and another right to left; concatenate their states per step.

    Output shape (T, batch, 2 * hidden), the same layout as nn.RNN(bidirectional=True).
    """
    fwd = run_rnn(xs, h0_fwd, *params_fwd)
    bwd = run_rnn(xs[::-1], h0_bwd, *params_bwd)[::-1]   # reverse in, reverse back out
    return np.concatenate([fwd, bwd], axis=2)


def clip_by_global_norm(grads: list[np.ndarray], max_norm: float) -> tuple[list[np.ndarray], float]:
    """Scale all gradients together so their joint L2 norm is at most max_norm.

    Returns the clipped list and the norm before clipping (as clip_grad_norm_ does).
    """
    total = float(np.sqrt(sum(np.sum(g ** 2) for g in grads)))
    scale = min(1.0, max_norm / (total + 1e-6))
    return [g * scale for g in grads], total


def linear_rnn_jacobian_norms(W: np.ndarray, steps: int) -> list[float]:
    """Spectral norms of d h_t / d h_0 = W^t for a linear RNN h_t = W h_{t-1}, t = 1..steps."""
    norms, J = [], np.eye(W.shape[0])
    for _ in range(steps):
        J = W @ J
        norms.append(float(np.linalg.norm(J, 2)))
    return norms
