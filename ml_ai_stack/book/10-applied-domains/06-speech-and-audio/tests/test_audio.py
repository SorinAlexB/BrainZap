import itertools

import numpy as np
import pytest
import scipy.fft
import scipy.signal as sg
import torch

import audio_speech as au
from audio_solutions import (alias_frequency, bin_width_hz, count_ctc_alignments, frame_seconds, istft_overlap_add,
                             mel_filterbank_area_normalized, n_frames)


# ------------------------------------------------------------ Fourier and STFT

@pytest.mark.parametrize("n", [1, 2, 8, 64, 100])
def test_dft_matches_numpy(n):
    x = np.random.default_rng(n).standard_normal(n)
    assert np.allclose(au.dft(x), np.fft.fft(x), atol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 8, 128])
def test_fft_radix2_matches_numpy(n):
    x = np.random.default_rng(n).standard_normal(n) + 1j * np.random.default_rng(n + 1).standard_normal(n)
    assert np.allclose(au.fft_radix2(x), np.fft.fft(x), atol=1e-9)


def test_fft_radix2_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        au.fft_radix2(np.ones(6))


def test_pure_tone_peak_and_aliasing():
    for freq, expected in ((400.0, 400.0), (900.0, 100.0)):
        x = au.sine(freq, 1.0, 1000)
        spec = np.abs(np.fft.rfft(x))
        assert np.fft.rfftfreq(len(x), 1 / 1000)[spec.argmax()] == pytest.approx(expected)
    assert alias_frequency(900, 1000) == 100 and alias_frequency(400, 1000) == 400 and alias_frequency(1300, 1000) == 300


def test_stft_matches_scipy_and_torch():
    x = au.linear_chirp(300, 3000, 1.0, 8000)
    mine = au.stft(x, 256, 128)
    _, _, z = sg.stft(x, 8000, window="hann", nperseg=256, noverlap=128, boundary=None, padded=False)
    assert np.allclose(z.T * au.hann_window(256).sum(), mine, atol=1e-9)
    t = torch.stft(torch.tensor(x), 256, 128, window=torch.hann_window(256, dtype=torch.float64), center=False,
                   return_complex=True)
    assert np.allclose(t.T.numpy(), mine, atol=1e-9)


def test_hann_window_matches_scipy():
    assert np.allclose(au.hann_window(64), sg.get_window("hann", 64))


def test_chirp_ridge_follows_instantaneous_frequency():
    sr = 8000
    s = au.power_spectrogram(au.linear_chirp(300, 3000, 1.0, sr), 256, 128)
    centres = (np.arange(len(s)) * 128 + 128) / sr
    assert np.abs(s.argmax(1) * sr / 256 - (300 + 2700 * centres)).max() <= 31.25


def test_frame_counts_and_resolution():
    x = np.arange(1000.0)
    assert au.frame_signal(x, 256, 128).shape == (n_frames(1000, 256, 128), 256) == (6, 256)
    assert bin_width_hz(8000, 256) * frame_seconds(8000, 256) == pytest.approx(1.0)
    assert au.frame_signal(x, 256, 128)[1, 0] == 128


def test_longer_window_resolves_close_tones():
    sr = 8000
    x = au.sine(300, 1, sr) + au.sine(340, 1, sr)
    peaks = {}
    for n in (64, 512):
        mag = np.abs(au.stft(x, n, n // 2)).mean(0)
        peaks[n] = len(sg.find_peaks(mag, height=0.2 * mag.max())[0])
    assert peaks == {64: 1, 512: 2}


def test_istft_overlap_add_reconstructs_interior():
    x = np.random.default_rng(0).standard_normal(2048)
    y = istft_overlap_add(au.stft(x, 256, 128), 256, 128)
    assert np.allclose(y[128:1920], x[128:1920], atol=1e-9)


# ------------------------------------------------------------ mel and MFCC

def test_mel_roundtrip_and_anchor():
    f = np.array([0.0, 100.0, 1000.0, 4000.0])
    assert np.allclose(au.mel_to_hz(au.hz_to_mel(f)), f)
    assert au.hz_to_mel(1000.0) == pytest.approx(1000.0, abs=0.05)


def test_mel_filterbank_structure():
    fb = au.mel_filterbank(8000, 256, 8)
    assert fb.shape == (8, 129) and (fb >= 0).all() and fb.max() <= 1.0 + 1e-12
    # triangles are equally spaced on the mel scale: centres of mass are
    centres = np.array([np.average(np.arange(129) * 8000 / 256, weights=w) for w in fb])
    assert (np.diff(centres) > 0).all() and (np.diff(np.diff(centres)) > 0).all()   # Hz spacing grows
    # every bin above the first filter's start and below the last filter's end is covered
    assert (fb.sum(0)[2:-6] > 0).all()


def test_mel_filterbank_against_loop_definition():
    sr, n_fft, n_mels = 8000, 128, 6
    fb = au.mel_filterbank(sr, n_fft, n_mels)
    pts = au.mel_to_hz(np.linspace(au.hz_to_mel(0), au.hz_to_mel(sr / 2), n_mels + 2))
    for i in range(n_mels):
        for k in range(n_fft // 2 + 1):
            f = k * sr / n_fft
            lo, mid, hi = pts[i: i + 3]
            want = (f - lo) / (mid - lo) if lo <= f <= mid else (hi - f) / (hi - mid) if mid < f <= hi else 0.0
            assert fb[i, k] == pytest.approx(want, abs=1e-12)


def test_dct_matrix_matches_scipy_and_is_orthonormal():
    x = np.random.default_rng(0).standard_normal((5, 20))
    assert np.allclose(x @ au.dct_matrix(20, 20).T, scipy.fft.dct(x, type=2, norm="ortho", axis=1))
    c = au.dct_matrix(20, 20)
    assert np.allclose(c @ c.T, np.eye(20), atol=1e-12)


def test_mfcc_shape_and_truncation():
    lm = np.random.default_rng(0).standard_normal((7, 20))
    assert au.mfcc(lm, 13).shape == (7, 13)
    assert np.allclose(au.mfcc(lm, 13), au.mfcc(lm, 20)[:, :13])


def test_area_normalised_filters_have_unit_area():
    fb = mel_filterbank_area_normalized(8000, 8192, 8)
    area = fb.sum(1) * 8000 / 8192
    assert np.allclose(area, 1.0, atol=0.01)


# ------------------------------------------------------------ CTC

def _random_logprobs(t, c, seed):
    return torch.log_softmax(torch.randn(t, c, generator=torch.Generator().manual_seed(seed)), -1)


@pytest.mark.parametrize("target", [[1], [1, 2], [1, 1], [2, 1, 2], []])
def test_ctc_equals_brute_force(target):
    lp = _random_logprobs(6, 3, 0)
    assert au.ctc_loss(lp, target).item() == pytest.approx(au.ctc_brute_force(lp, target).item(), abs=1e-4)


def test_ctc_collapse():
    assert au.ctc_collapse([0, 1, 1, 0, 1, 2, 2, 0]) == [1, 1, 2]
    assert au.ctc_collapse([1, 1, 1]) == [1] and au.ctc_collapse([0, 0]) == []


def test_ctc_repeated_label_needs_a_blank():
    lp = _random_logprobs(2, 3, 1)
    assert au.ctc_loss(lp, [1, 1]).item() > 1e20          # T = 2 cannot emit 1, 1
    lp3 = _random_logprobs(3, 3, 1)
    only = -(lp3[0, 1] + lp3[1, 0] + lp3[2, 1])            # the single path 1, blank, 1
    assert au.ctc_loss(lp3, [1, 1]).item() == pytest.approx(only.item(), abs=1e-5)


def test_ctc_matches_torch_with_padding_and_gradients():
    g = torch.Generator().manual_seed(0)
    n, t_max, c = 4, 12, 5
    logits = torch.randn(n, t_max, c, generator=g, requires_grad=True)
    lp = torch.log_softmax(logits, -1)
    targets = torch.tensor([[1, 2, 3], [4, 4, 0], [2, 0, 0], [1, 3, 1]])
    in_len, tg_len = torch.tensor([12, 10, 7, 12]), torch.tensor([3, 2, 1, 3])
    mine = au.ctc_loss_batch(lp, targets, in_len, tg_len)
    ref = torch.nn.CTCLoss(blank=0, reduction="none")(lp.transpose(0, 1), targets, in_len, tg_len)
    assert torch.allclose(mine, ref, atol=1e-4)
    g_mine, = torch.autograd.grad(mine.sum(), logits, retain_graph=True)
    lp2 = torch.log_softmax(logits, -1)
    ref2 = torch.nn.CTCLoss(blank=0, reduction="none")(lp2.transpose(0, 1), targets, in_len, tg_len)
    g_ref, = torch.autograd.grad(ref2.sum(), logits)
    assert torch.allclose(g_mine, g_ref, atol=1e-4)
    assert torch.isfinite(g_mine).all()


def test_ctc_empty_target_is_all_blank():
    lp = _random_logprobs(4, 3, 2)
    assert au.ctc_loss(lp, []).item() == pytest.approx(-lp[:, 0].sum().item(), abs=1e-5)


def test_greedy_decode_and_edit_distance():
    lp = torch.log(torch.tensor([[0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]))
    assert au.ctc_greedy_decode(lp) == [1, 2]
    assert au.edit_distance([1, 2, 3], [1, 3]) == 1 and au.edit_distance([], [1, 2]) == 2
    assert au.edit_distance([1, 2, 3], [1, 2, 3]) == 0 and au.edit_distance([1], [2]) == 1


@pytest.mark.parametrize("t_len,target", [(3, [1, 1]), (5, [1, 2]), (6, [1, 1, 2]), (4, [])])
def test_count_alignments_matches_enumeration_and_uniform_loss(t_len, target):
    brute = sum(1 for p in itertools.product(range(3), repeat=t_len) if au.ctc_collapse(list(p)) == target)
    assert count_ctc_alignments(t_len, target) == brute
    uniform = torch.full((t_len, 3), -np.log(3.0))
    want = t_len * np.log(3.0) - np.log(brute)
    assert au.ctc_loss(uniform, target).item() == pytest.approx(want, abs=1e-4)


# ------------------------------------------------------------ the toy recognizer

def test_toy_recognizer_learns():
    feats, labels = au.make_dataset(200, 0)
    tf, tl = au.make_dataset(40, 1)
    torch.manual_seed(0)
    model = au.TinyCTC()
    losses = au.train_ctc(model, feats, labels, steps=250, lr=0.02)
    mean, std = torch.cat(feats).mean(0), torch.cat(feats).std(0)
    assert losses[-1] < 0.1 * losses[0]
    assert au.label_error_rate(model, tf, tl, mean, std) < 0.1


def test_synthetic_tone_has_expected_frequency():
    rng = np.random.default_rng(0)
    x = au.make_utterance([2], rng)
    spec = np.abs(np.fft.rfft(x))
    assert np.fft.rfftfreq(len(x), 1 / au.SR)[spec.argmax()] == pytest.approx(au.TONES[2], abs=15)
