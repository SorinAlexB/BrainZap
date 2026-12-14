"""Reference solutions for the chapter 10.6 exercises.

Exercise 1 (written part). A real tone at f Hz sampled at sr Hz is indistinguishable from
every tone at f + k sr (k an integer), because sin(2 pi (f + k sr) n / sr) = sin(2 pi f n / sr)
at the sample times. Folded into [0, sr/2], the apparent frequency is |f - sr round(f / sr)|.

Exercise 2 (written part). A frame of n_fft samples lasts n_fft / sr seconds; neighbouring
FFT bins are sr / n_fft Hz apart. Their product is 1: finer frequency resolution costs
the same factor of time resolution.

Exercise 3 (written part). Triangle with base (f_hi - f_lo) and height 1 has area (f_hi - f_lo) / 2,
so scaling by 2 / (f_hi - f_lo) gives area 1 (this is the "Slaney" normalisation). It stops
high-frequency filters, which are wider, from collecting more energy for the same spectral density.

Exercise 4 (written part). With a Hann window and hop = n_fft / 2, the shifted windows sum to
exactly 1, so overlap-adding the inverse transforms of the frames returns the signal
(away from the first and last n_fft - hop samples, where fewer windows overlap).

Exercise 5 (written part). Run the CTC forward recursion with every output probability
replaced by 1: the table then counts alignments. Under a uniform output distribution every
alignment has probability C^-T, so the loss is T log C - log(number of alignments).
"""
from __future__ import annotations

import numpy as np

from audio_speech import hann_window, hz_to_mel, mel_filterbank, mel_to_hz


def alias_frequency(freq: float, sr: float) -> float:
    """Apparent frequency in [0, sr/2] of a real tone sampled at sr."""
    return float(abs(freq - sr * round(freq / sr)))


def n_frames(n_samples: int, n_fft: int, hop: int) -> int:
    """Number of full frames in an unpadded STFT."""
    return 1 + (n_samples - n_fft) // hop


def bin_width_hz(sr: float, n_fft: int) -> float:
    return sr / n_fft


def frame_seconds(sr: float, n_fft: int) -> float:
    return n_fft / sr


def mel_filterbank_area_normalized(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Mel filterbank with each triangle scaled to unit area (in Hz)."""
    fb = mel_filterbank(sr, n_fft, n_mels)
    edges = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2), n_mels + 2))
    return fb * (2.0 / (edges[2:] - edges[:-2]))[:, None]


def istft_overlap_add(spec: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Inverse of `stft` with a periodic Hann window at hop = n_fft / 2, by overlap-add."""
    assert hop * 2 == n_fft
    frames = np.fft.irfft(spec, n=n_fft, axis=1)
    out = np.zeros(hop * (len(frames) - 1) + n_fft)
    for i, f in enumerate(frames):
        out[i * hop: i * hop + n_fft] += f
    return out


def count_ctc_alignments(t_len: int, target: list[int], blank: int = 0) -> int:
    """Number of length-t_len label paths that collapse to `target` (CTC forward recursion on counts)."""
    ext = [blank]
    for lab in target:
        ext += [lab, blank]
    s_len = len(ext)
    alpha = [0] * s_len
    alpha[0] = 1
    if s_len > 1:
        alpha[1] = 1
    for _ in range(1, t_len):
        new = [0] * s_len
        for s in range(s_len):
            new[s] = alpha[s] + (alpha[s - 1] if s >= 1 else 0)
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                new[s] += alpha[s - 2]
        alpha = new
    return alpha[-1] + (alpha[-2] if s_len > 1 else 0)


__all__ = ["alias_frequency", "n_frames", "bin_width_hz", "frame_seconds", "mel_filterbank_area_normalized",
           "istft_overlap_add", "count_ctc_alignments", "hann_window"]
