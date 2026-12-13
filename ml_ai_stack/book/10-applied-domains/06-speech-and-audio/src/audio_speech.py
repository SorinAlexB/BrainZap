"""Speech and audio from scratch (chapter 10.6): DFT, STFT, mel filterbank, MFCC, CTC.

Everything here works on synthetic signals. Conventions:
- a waveform is a 1-D float array sampled at `sr` Hz;
- a spectrogram has shape (frames, bins) with bins = n_fft // 2 + 1;
- CTC log-probabilities have shape (T, C) with class 0 = the blank symbol.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- signals

def sine(freq: float, dur: float, sr: int, amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """amp * sin(2 pi freq t + phase), sampled at t = n / sr for n = 0 .. round(dur sr) - 1."""
    t = np.arange(int(round(dur * sr))) / sr
    return amp * np.sin(2 * np.pi * freq * t + phase)


def linear_chirp(f0: float, f1: float, dur: float, sr: int) -> np.ndarray:
    """A sine whose instantaneous frequency rises linearly from f0 to f1 over dur seconds."""
    t = np.arange(int(round(dur * sr))) / sr
    return np.sin(2 * np.pi * (f0 * t + (f1 - f0) / (2 * dur) * t ** 2))


# ---------------------------------------------------------------- Fourier transform

def dft_matrix(n: int) -> np.ndarray:
    """F[k, m] = exp(-2 pi i k m / n), so that X = F @ x is the discrete Fourier transform."""
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n)


def dft(x: np.ndarray) -> np.ndarray:
    """The O(n^2) definition X_k = sum_m x_m exp(-2 pi i k m / n)."""
    return dft_matrix(len(x)) @ x


def fft_radix2(x: np.ndarray) -> np.ndarray:
    """Cooley-Tukey: split into even and odd samples, recurse, combine. Length must be a power of 2."""
    n = len(x)
    if n == 1:
        return x.astype(complex)
    if n & (n - 1):
        raise ValueError("length must be a power of 2")
    even, odd = fft_radix2(x[0::2]), fft_radix2(x[1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddle, even - twiddle])


# ---------------------------------------------------------------- STFT and spectrograms

def frame_signal(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Overlapping frames, shape (1 + (len(x) - n_fft) // hop, n_fft). No padding."""
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]


def hann_window(n: int) -> np.ndarray:
    """Periodic Hann window 0.5 - 0.5 cos(2 pi m / n), the default of scipy.signal.get_window and torch.hann_window."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def stft(x: np.ndarray, n_fft: int = 256, hop: int = 128, window: np.ndarray | None = None) -> np.ndarray:
    """Short-time Fourier transform, shape (frames, n_fft // 2 + 1), complex."""
    w = hann_window(n_fft) if window is None else window
    return np.fft.rfft(frame_signal(x, n_fft, hop) * w, axis=1)


def power_spectrogram(x: np.ndarray, n_fft: int = 256, hop: int = 128) -> np.ndarray:
    return np.abs(stft(x, n_fft, hop)) ** 2


# ---------------------------------------------------------------- mel scale, filterbank, MFCC

def hz_to_mel(f):
    """The common (HTK / O'Shaughnessy) formula 2595 log10(1 + f / 700)."""
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """Triangular filters, shape (n_mels, n_fft // 2 + 1), each peaking at 1.

    Filter i rises linearly from the (i)th to the (i+1)th and falls to the (i+2)th of
    n_mels + 2 points that are equally spaced on the mel scale between fmin and fmax.
    """
    fmax = sr / 2 if fmax is None else fmax
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[i] = np.clip(np.minimum(up, down), 0.0, None)
    return fb


def log_mel_spectrogram(x: np.ndarray, sr: int, n_fft: int = 256, hop: int = 128, n_mels: int = 20,
                        eps: float = 1e-10) -> np.ndarray:
    """log(mel filterbank applied to the power spectrogram), shape (frames, n_mels)."""
    fb = mel_filterbank(sr, n_fft, n_mels)
    return np.log(power_spectrogram(x, n_fft, hop) @ fb.T + eps)


def dct_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Orthonormal DCT-II basis, shape (n_out, n_in): C[k, m] = s_k sqrt(2/n) cos(pi k (m + 1/2) / n), s_0 = 1/sqrt 2."""
    m = np.arange(n_in)
    k = np.arange(n_out)[:, None]
    c = np.sqrt(2.0 / n_in) * np.cos(np.pi * k * (m + 0.5) / n_in)
    c[0] *= 1 / np.sqrt(2)
    return c


def mfcc(log_mel: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
    """Mel-frequency cepstral coefficients: the first n_mfcc DCT-II coefficients of each log-mel frame."""
    return log_mel @ dct_matrix(log_mel.shape[1], n_mfcc).T


# ---------------------------------------------------------------- CTC

NEG = -1e30   # a finite stand-in for log 0: keeps gradients free of NaN


def ctc_loss_batch(log_probs: torch.Tensor, targets: torch.Tensor, input_lengths: torch.Tensor,
                   target_lengths: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """Per-sequence negative log-likelihood -log p(target | input) under CTC, shape (B,).

    log_probs: (B, T, C) log-softmax outputs; targets: (B, S) padded labels (never blank);
    input_lengths, target_lengths: (B,). The forward algorithm runs over the extended label
    sequence blank, l1, blank, l2, ..., lL, blank, in log space, for the whole batch at once.
    A sequence that cannot be aligned (T too short) gets a loss around 1e30.
    """
    n_batch, t_len, _ = log_probs.shape
    s_ext = 2 * targets.shape[1] + 1
    ext = torch.full((n_batch, s_ext), blank, dtype=torch.long)
    ext[:, 1::2] = targets
    # a skip s-2 -> s is allowed when l'_s is not blank and differs from l'_{s-2}
    skip = torch.zeros(n_batch, s_ext, dtype=torch.bool)
    skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    pad1, pad2 = torch.full((n_batch, 1), NEG), torch.full((n_batch, 2), NEG)
    emit = lambda t: log_probs[:, t].gather(1, ext)                     # (B, S') log y_t(l'_s)
    alpha = torch.full((n_batch, s_ext), NEG)
    alpha[:, 0] = emit(0)[:, 0]
    if s_ext > 1:
        alpha[:, 1] = emit(0)[:, 1]
    for t in range(1, t_len):
        step = torch.cat([pad1, alpha[:, :-1]], dim=1)[:, :s_ext]
        jump = torch.where(skip, torch.cat([pad2, alpha[:, :-2]], dim=1)[:, :s_ext], torch.full_like(alpha, NEG))
        new = torch.logsumexp(torch.stack([alpha, step, jump]), dim=0) + emit(t)
        alpha = torch.where((t < input_lengths)[:, None], new, alpha)
    last = alpha.gather(1, (2 * target_lengths)[:, None])[:, 0]
    before = alpha.gather(1, (2 * target_lengths - 1).clamp(min=0)[:, None])[:, 0]
    before = torch.where(target_lengths > 0, before, torch.full_like(before, NEG))
    return -torch.logaddexp(last, before)


def ctc_loss(log_probs: torch.Tensor, target: list[int], blank: int = 0) -> torch.Tensor:
    """CTC negative log-likelihood of one sequence; log_probs has shape (T, C). A scalar tensor."""
    t_len = log_probs.shape[0]
    targets = torch.tensor([target], dtype=torch.long).reshape(1, len(target))
    return ctc_loss_batch(log_probs[None], targets, torch.tensor([t_len]), torch.tensor([len(target)]), blank)[0]


def ctc_collapse(path: list[int], blank: int = 0) -> list[int]:
    """Merge repeats, then drop blanks: the map from alignments to label sequences."""
    out, prev = [], None
    for p in path:
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return out


def ctc_brute_force(log_probs: torch.Tensor, target: list[int], blank: int = 0) -> torch.Tensor:
    """-log of the sum over every one of C^T alignments that collapses to `target`. Only for tiny T."""
    t_len, n_cls = log_probs.shape
    total = []
    for path in itertools.product(range(n_cls), repeat=t_len):
        if ctc_collapse(list(path), blank) == list(target):
            total.append(sum(log_probs[t, c] for t, c in enumerate(path)))
    if not total:
        return torch.tensor(float("inf"))
    return -torch.logsumexp(torch.stack(total), dim=0)


def ctc_greedy_decode(log_probs: torch.Tensor, blank: int = 0) -> list[int]:
    """Best-path decoding: argmax per frame, then collapse."""
    return ctc_collapse(log_probs.argmax(-1).tolist(), blank)


def edit_distance(a: list[int], b: list[int]) -> int:
    """Levenshtein distance between two sequences (insertions, deletions, substitutions cost 1)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------- a toy speech recognizer

SR = 8000
TONES = [400.0, 700.0, 1000.0, 1400.0, 1900.0, 2600.0]       # symbol k (1-based class k + 1) is a tone at TONES[k]


def make_utterance(symbols: list[int], rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Each symbol is a tone of 80-160 ms, separated by 30-60 ms of silence, plus a little noise."""
    parts = [np.zeros(int(0.03 * sr))]
    for s in symbols:
        parts.append(sine(TONES[s], rng.uniform(0.08, 0.16), sr, amp=rng.uniform(0.5, 1.0), phase=rng.uniform(0, 6.28)))
        parts.append(np.zeros(int(rng.uniform(0.03, 0.06) * sr)))
    x = np.concatenate(parts)
    return x + 0.05 * rng.standard_normal(len(x))


def make_dataset(n: int, seed: int, min_len: int = 2, max_len: int = 4) -> tuple[list[torch.Tensor], list[list[int]]]:
    """n utterances as log-mel features (frames, 20), and their label sequences over classes 1..6."""
    rng = np.random.default_rng(seed)
    feats, labels = [], []
    for _ in range(n):
        symbols = rng.integers(0, len(TONES), size=rng.integers(min_len, max_len + 1)).tolist()
        x = make_utterance(symbols, rng)
        feats.append(torch.tensor(log_mel_spectrogram(x, SR, n_fft=200, hop=80, n_mels=20), dtype=torch.float32))
        labels.append([s + 1 for s in symbols])
    return feats, labels


class TinyCTC(nn.Module):
    """Bidirectional GRU over feature frames, then a linear layer to (blank + symbols) classes."""

    def __init__(self, n_feats: int = 20, hidden: int = 32, n_classes: int = len(TONES) + 1):
        super().__init__()
        self.gru = nn.GRU(n_feats, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, frames, feats) -> log-probabilities (batch, frames, classes)."""
        return torch.log_softmax(self.out(self.gru(x)[0]), dim=-1)


def pad_batch(feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(f) for f in feats])
    return nn.utils.rnn.pad_sequence(feats, batch_first=True), lengths


def train_ctc(model: TinyCTC, feats: list[torch.Tensor], labels: list[list[int]], steps: int = 150,
              lr: float = 0.01, batch: int = 32, seed: int = 0) -> list[float]:
    """Train with the from-scratch ctc_loss (mean over the batch of loss / target length)."""
    g = torch.Generator().manual_seed(seed)
    mean, std = torch.cat(feats).mean(0), torch.cat(feats).std(0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randperm(len(feats), generator=g)[:batch].tolist()
        x, lens = pad_batch([(feats[i] - mean) / std for i in idx])
        lp = model(x)
        tl = torch.tensor([len(labels[i]) for i in idx])
        tg = nn.utils.rnn.pad_sequence([torch.tensor(labels[i]) for i in idx], batch_first=True)
        loss = (ctc_loss_batch(lp, tg, lens, tl) / tl).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def label_error_rate(model: TinyCTC, feats: list[torch.Tensor], labels: list[list[int]], mean: torch.Tensor,
                     std: torch.Tensor) -> float:
    """Total edit distance between greedy decodings and references, divided by total reference length."""
    errs = total = 0
    with torch.no_grad():
        for f, lab in zip(feats, labels):
            lp = model(((f - mean) / std)[None])[0]
            errs += edit_distance(ctc_greedy_decode(lp), lab)
            total += len(lab)
    return errs / total
