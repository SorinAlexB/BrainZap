"""State-space models from scratch (chapter 9.13).

Single-input single-output SSM, continuous time:   x'(t) = A x(t) + B u(t),   y(t) = C x(t) + D u(t)
with A (N, N), B (N, 1), C (1, N), D scalar. After discretization with step size delta:
    x_k = Abar x_{k-1} + Bbar u_k,   y_k = C x_k + D u_k           (recurrent view)
    y   = K * u + D u  with  K_j = C Abar^j Bbar                    (convolutional view)
Also: a diagonal multi-channel SSM layer (torch), a selective (Mamba-style) scan and the
parallel scan that makes it fast, and the HiPPO-LegS matrix.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import expm


# ---------------------------------------------------------------- discretization

def discretize_zoh(a: np.ndarray, b: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order hold: Abar = exp(delta A), Bbar = A^{-1} (Abar - I) B. Needs invertible A."""
    abar = expm(delta * a)
    bbar = np.linalg.solve(a, (abar - np.eye(len(a))) @ b)
    return abar, bbar


def discretize_bilinear(a: np.ndarray, b: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear (Tustin) rule: Abar = (I - dA/2)^{-1} (I + dA/2), Bbar = (I - dA/2)^{-1} d B."""
    eye = np.eye(len(a))
    inv = np.linalg.inv(eye - delta / 2 * a)
    return inv @ (eye + delta / 2 * a), inv @ (delta * b)


def discretize_euler(a: np.ndarray, b: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Forward Euler: Abar = I + delta A, Bbar = delta B."""
    return np.eye(len(a)) + delta * a, delta * b


# ---------------------------------------------------------------- the two views

def ssm_recurrent(abar: np.ndarray, bbar: np.ndarray, c: np.ndarray, u: np.ndarray, d: float = 0.0) -> np.ndarray:
    """Run x_k = Abar x_{k-1} + Bbar u_k, y_k = C x_k + D u_k from x_{-1} = 0. u has shape (L,)."""
    x = np.zeros((abar.shape[0], 1))
    y = np.empty(len(u))
    for k, uk in enumerate(u):
        x = abar @ x + bbar * uk
        y[k] = (c @ x).item() + d * uk
    return y


def ssm_kernel(abar: np.ndarray, bbar: np.ndarray, c: np.ndarray, length: int) -> np.ndarray:
    """K_j = C Abar^j Bbar for j = 0 .. length-1, by repeated multiplication."""
    k = np.empty(length)
    v = bbar.copy()
    for j in range(length):
        k[j] = (c @ v).item()
        v = abar @ v
    return k


def causal_conv_direct(k: np.ndarray, u: np.ndarray) -> np.ndarray:
    """y_t = sum_{j<=t} k_j u_{t-j}, O(L^2)."""
    return np.convolve(u, k)[: len(u)]


def causal_conv_fft(k: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The same causal convolution via the FFT, O(L log L). Pads to avoid wrap-around."""
    n = 1 << (2 * len(u) - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(k, n) * np.fft.rfft(u, n), n)[: len(u)]


# ---------------------------------------------------------------- HiPPO

def hippo_legs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The HiPPO-LegS pair (A, B) used to initialise S4:
    A[i, j] = -sqrt((2i+1)(2j+1)) for i > j, -(i+1) for i = j, 0 above the diagonal; B[i] = sqrt(2i+1)."""
    idx = np.arange(n)
    a = -np.sqrt(np.outer(2 * idx + 1, 2 * idx + 1))
    a = np.tril(a, -1) + np.diag(-(idx + 1.0))
    return a, np.sqrt(2 * idx + 1.0)[:, None]


# ---------------------------------------------------------------- diagonal SSM layer (S4D-style, real poles)

class DiagonalSSM(nn.Module):
    """H independent channels, each an N-state SSM with diagonal A = -exp(log_neg_a) < 0.

    Input and output have shape (batch, L, H). `forward` uses the convolution view (FFT);
    `recurrent` uses the recurrence view. Discretization is zero-order hold, which is
    elementwise for diagonal A: Abar = exp(delta a), Bbar = (Abar - 1) / a * b.
    """

    def __init__(self, channels: int, state: int, delta_range: tuple[float, float] = (0.001, 0.1)):
        super().__init__()
        self.log_neg_a = nn.Parameter(torch.log(torch.arange(1, state + 1, dtype=torch.float32)).repeat(channels, 1))
        self.b = nn.Parameter(torch.ones(channels, state))
        self.c = nn.Parameter(torch.randn(channels, state) / state ** 0.5)
        self.d = nn.Parameter(torch.zeros(channels))
        lo, hi = delta_range
        self.log_delta = nn.Parameter(torch.rand(channels) * (np.log(hi) - np.log(lo)) + np.log(lo))

    def discrete(self) -> tuple[torch.Tensor, torch.Tensor]:
        a = -torch.exp(self.log_neg_a)                       # (H, N)
        delta = torch.exp(self.log_delta)[:, None]           # (H, 1)
        abar = torch.exp(delta * a)
        bbar = (abar - 1) / a * self.b
        return abar, bbar

    def kernel(self, length: int) -> torch.Tensor:
        """(H, L) kernel K_j = sum_n C_n Abar_n^j Bbar_n."""
        abar, bbar = self.discrete()
        j = torch.arange(length, dtype=abar.dtype)
        powers = abar[:, :, None] ** j                       # (H, N, L)
        return torch.einsum("hn,hn,hnl->hl", self.c, bbar, powers)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        length = u.shape[1]
        k = self.kernel(length)
        n = 2 * length
        y = torch.fft.irfft(torch.fft.rfft(k, n) * torch.fft.rfft(u.transpose(1, 2), n), n)[..., :length]
        return y.transpose(1, 2) + u * self.d

    def recurrent(self, u: torch.Tensor) -> torch.Tensor:
        abar, bbar = self.discrete()
        x = torch.zeros(u.shape[0], *abar.shape)             # (B, H, N)
        ys = []
        for t in range(u.shape[1]):
            x = abar * x + bbar * u[:, t, :, None]
            ys.append((x * self.c).sum(-1) + self.d * u[:, t])
        return torch.stack(ys, dim=1)


# ---------------------------------------------------------------- scans and the selective SSM

def linear_scan_sequential(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """h_t = a_t h_{t-1} + b_t with h_{-1} = 0, along dim 0. a, b have the same shape (L, ...)."""
    h = torch.zeros_like(b[0])
    out = []
    for t in range(a.shape[0]):
        h = a[t] * h + b[t]
        out.append(h)
    return torch.stack(out)


def linear_scan_parallel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The same recurrence in ceil(log2 L) vectorised rounds (Hillis-Steele prefix scan).

    The pairs (a, b) compose associatively: applying (a1, b1) then (a2, b2) is (a2 a1, a2 b1 + b2).
    """
    a, b = a.clone(), b.clone()
    shift = 1
    while shift < a.shape[0]:
        b = torch.cat([b[:shift], a[shift:] * b[:-shift] + b[shift:]])
        a = torch.cat([a[:shift], a[shift:] * a[:-shift]])
        shift *= 2
    return b


def selective_ssm(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
                  parallel: bool = False) -> torch.Tensor:
    """Mamba-style selective SSM for one sequence.

    u, delta: (L, D) input and per-step, per-channel step size (> 0); a: (D, N) negative reals;
    b, c: (L, N) input-dependent. State h has shape (D, N):
        h_t = exp(delta_t a) * h_{t-1} + (delta_t * b_t) * u_t ,   y_t = sum_n c_t[n] h_t[:, n].
    (Mamba's reference code discretizes A with zero-order hold and B with the simpler delta * B.)
    """
    abar = torch.exp(delta[:, :, None] * a)                              # (L, D, N)
    bu = delta[:, :, None] * b[:, None, :] * u[:, :, None]               # (L, D, N)
    scan = linear_scan_parallel if parallel else linear_scan_sequential
    h = scan(abar, bu)
    return (h * c[:, None, :]).sum(-1)
