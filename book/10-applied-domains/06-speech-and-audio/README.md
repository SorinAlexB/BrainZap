# 10.6 Speech and audio

> Track: **Deep** · Time: ~85 min · Prerequisites: [9.3 RNNs and LSTMs](../../09-architectures/03-rnns-and-lstms/README.md), [7.6 Hidden Markov models](../../07-statistical-learning-theory/06-hidden-markov-models/README.md), [1.9 Dynamic programming](../../01-cs-foundations/09-dynamic-programming/README.md)
>
> You will be able to: explain sampling and aliasing, compute a short-time Fourier transform, a mel spectrogram and MFCCs from scratch and check them against SciPy and PyTorch, and derive and implement the CTC loss, checking it against brute-force enumeration and `torch.nn.CTCLoss`.

**Origin.** The Fourier transform dates to [Fourier's work on heat (1822)](#references), and the fast algorithm that made it practical to [Cooley and Tukey (1965)](#references). The sampling theorem is associated with [Nyquist (1928)](#references) and [Shannon (1949)](#references). The mel scale was proposed by [Stevens, Volkmann and Newman (1937)](#references) from listening experiments, and MFCC features were introduced for speech recognition by [Davis and Mermelstein (1980)](#references). The CTC loss is from [Graves, Fernández, Gomez and Schmidhuber (2006)](#references). Whisper ([Radford et al. 2022](#references)) is a recent example of the pipeline you build here: log-mel features feeding a Transformer.

## Why this matters

A waveform is 16,000 numbers per second of speech, with no obvious structure in the raw numbers: shifting a word by one millisecond changes every sample. Almost every audio model first turns the waveform into a spectrogram, an image-like array of how much energy is at each frequency at each moment. Then it faces a second problem that images and text rarely have: the input has far more time steps (frames) than the output has symbols (letters or words), and nobody tells the model which frame belongs to which letter. CTC is the standard answer to that alignment problem. If you can build both pieces, you can read the front end of nearly any speech system.

## Intuition

Sound is air pressure over time. A microphone and an analog-to-digital converter measure it at fixed intervals, giving a list of numbers. A pure tone is a sine wave; a vowel is a stack of sine waves at multiples of the speaker's pitch, with some of them boosted by the resonances of the vocal tract; a consonant like "s" is closer to noise. What distinguishes "ee" from "ah" is *which frequencies are strong*, and what distinguishes words is how that changes over time.

So we cut the signal into short overlapping frames (tens of milliseconds, short enough that the sound is roughly steady), compute the frequency content of each with a Fourier transform, and stack the results: time on one axis, frequency on the other. Then we mimic two properties of hearing. We compress frequency onto the **mel scale**, which resolves low frequencies finely and high frequencies coarsely, and we take a logarithm of the energy, because perceived loudness is roughly logarithmic.

At the output side, a model emits one label distribution per frame, about 100 per second, but a word of five letters lasts maybe half a second. CTC lets the model say "blank" on frames that carry no new letter and sums over every way of stretching the letters across the frames.

```mermaid
flowchart LR
    W[waveform] --> F[frames and window]
    F --> S[FFT: spectrogram]
    S --> M[mel filterbank + log]
    M --> C[optional DCT: MFCC]
    M --> N[neural network]
    C --> N
    N --> P[per-frame probabilities]
    P --> L[CTC loss or decoding]
```

## The idea, precisely

**Sampling.** A signal x(t) sampled every 1/sr seconds gives x[n] = x(n / sr). A tone of frequency f gives sin(2π f n / sr). Since sin(2π (f + k·sr) n / sr) = sin(2π f n / sr) for any integer k, tones that differ by a multiple of sr produce the same samples: this is **aliasing**. Only frequencies up to sr/2 (the **Nyquist frequency**) can be represented unambiguously. Speech recognition usually uses sr = 16,000 Hz (content up to 8 kHz), telephone audio 8,000 Hz, and music at CD quality 44,100 Hz.

**Discrete Fourier transform.** For n samples x₀..x_{n−1},

```text
X_k = Σ_{m=0..n-1} x_m · exp(−2π i · k m / n),      k = 0 .. n−1
```

where i² = −1 and exp(iθ) = cos θ + i sin θ. X_k measures how much of the sinusoid with k cycles per frame is present: its magnitude |X_k| is the amplitude (times n/2 for a real sine) and its angle the phase. For real x the second half is the mirror image of the first, so we keep k = 0..n/2, which are the frequencies k · sr / n Hz: neighbouring **bins** are sr/n Hz apart. Computing X by the definition costs O(n²); the Cooley-Tukey FFT splits the sum into even-index and odd-index samples, each a DFT of size n/2, and combines them with n/2 "twiddle factors", giving O(n log n).

**Windows and leakage.** A frame is a snippet cut out of a longer signal. Cutting abruptly is the same as multiplying by a rectangular window, and it smears a tone whose frequency is not exactly on a bin into neighbouring bins ("spectral leakage"). Multiplying the frame by a smooth window such as the Hann window w[m] = 0.5 − 0.5 cos(2π m / n) before the transform reduces the leakage far from the tone, at the price of a slightly wider peak.

**STFT.** For frame length n_fft and hop h, frame j covers samples jh .. jh + n_fft − 1. The short-time Fourier transform is

```text
STFT[j, k] = Σ_m w[m] x[jh + m] exp(−2π i k m / n_fft)
```

and the power spectrogram is |STFT|². The **time-frequency trade-off** is unavoidable: a frame lasts n_fft / sr seconds and its bins are sr / n_fft Hz apart, so their product is 1. A longer window separates close frequencies but blurs when things happen.

**Mel scale and filterbank.** A common formula (used by the HTK toolkit) is mel(f) = 2595 · log₁₀(1 + f / 700), roughly linear below 1 kHz and logarithmic above, and normalized so that mel(1000 Hz) ≈ 1000. A **mel filterbank** with M filters takes M + 2 points equally spaced on the mel axis between 0 and sr/2, converts them to Hz, and builds M triangles: triangle i rises from point i to point i+1 and falls to point i+2. Multiplying a power spectrum by the (M × bins) matrix of triangle weights gives M band energies; the logarithm of those is the **log-mel spectrogram**, the input of most modern speech models.

**MFCC.** Mel-frequency cepstral coefficients apply a discrete cosine transform (DCT-II) to each log-mel frame and keep the first 13 or so coefficients. The DCT is an orthonormal change of basis to cosines of increasing frequency *along the frequency axis*: the first few coefficients describe the smooth overall shape of the spectrum (largely the vocal-tract resonances), and the later ones the fine ripple (for voiced speech, largely the harmonics of the pitch). Keeping the first few therefore keeps the envelope. Neural models mostly use log-mel directly now, but MFCCs are still common with classical models and as a compact feature.

**CTC.** Let a network produce, for each of T frames, a distribution y_t over C classes, one of which (index 0 here) is the **blank** symbol. A **path** π = (π₁..π_T) picks one class per frame; assuming frames are conditionally independent given the input, p(π | x) = Π_t y_t(π_t). The collapse map B removes repeated symbols and then blanks, so B(a a ∅ a b b) = (a a b), where ∅ is the blank. The probability of a label sequence l is the sum over all paths that collapse to it:

```text
p(l | x) = Σ_{π : B(π) = l} Π_t y_t(π_t),       CTC loss = −log p(l | x)
```

There are exponentially many paths, but a dynamic program sums them. Build the extended sequence l' = (∅, l₁, ∅, l₂, ..., l_L, ∅) of length S = 2L + 1 and let α_t(s) be the total probability of all path prefixes of length t that end in position s of l' after collapsing correctly. Then

```text
α₁(0) = y₁(∅),   α₁(1) = y₁(l₁),   α₁(s) = 0 for s ≥ 2
α_t(s) = y_t(l'_s) · ( α_{t−1}(s) + α_{t−1}(s−1) + [l'_s ≠ ∅ and l'_s ≠ l'_{s−2}] · α_{t−1}(s−2) )
p(l | x) = α_T(S−1) + α_T(S−2)
```

The three terms are: stay on the same symbol, move to the next position in l', or skip over a blank (allowed only between two *different* labels, because between two equal labels the blank is what keeps them from merging). The cost is O(T · L). We work in log space with `logsumexp`. A consequence: a label sequence with r adjacent repeats needs T ≥ L + r frames. Gradients come from autograd; the forward-backward algorithm gives the same result. Decoding by **best path** takes the argmax class per frame and collapses it; this is cheap but not always the most probable label sequence, since many paths can share one labelling. Training quality is measured by the **label error rate**, edit distance divided by reference length ([1.9](../../01-cs-foundations/09-dynamic-programming/README.md)); for words this is the word error rate.

## Build it

The code is in [`src/audio_speech.py`](src/audio_speech.py).

### Step 1: sampling and aliasing

A 900 Hz tone sampled at 1,000 Hz has Nyquist frequency 500 Hz. Which frequency does the FFT report?

```python
import numpy as np
import torch

import audio_speech as au

def peak_hz(x, sr):
    return np.fft.rfftfreq(len(x), 1 / sr)[np.abs(np.fft.rfft(x)).argmax()]

print("400 Hz tone sampled at 1000 Hz appears at", peak_hz(au.sine(400, 1.0, 1000), 1000), "Hz")
print("900 Hz tone sampled at 1000 Hz appears at", peak_hz(au.sine(900, 1.0, 1000), 1000), "Hz")
```

Expected output:

```text
400 Hz tone sampled at 1000 Hz appears at 400.0 Hz
900 Hz tone sampled at 1000 Hz appears at 100.0 Hz
```

The 900 Hz tone is reported at |900 − 1000| = 100 Hz. Real converters put an analog low-pass filter before sampling so that content above sr/2 is removed instead of folded in.

### Step 2: the DFT, the FFT, and leakage

```python
x = np.random.default_rng(0).standard_normal(256)
print("DFT matrix vs numpy FFT:     ", np.abs(au.dft(x) - np.fft.fft(x)).max() < 1e-9)
print("recursive radix-2 vs numpy:  ", np.abs(au.fft_radix2(x) - np.fft.fft(x)).max() < 1e-9)

# leakage: a 440 Hz tone at sr = 8000 with 256-sample frames falls between bins (bin spacing 31.25 Hz)
tone = au.sine(440, 256 / 8000, 8000)
for name, w in (("rectangular", np.ones(256)), ("Hann", au.hann_window(256))):
    mag = np.abs(np.fft.rfft(tone * w))
    far = mag[40:].max() / mag.max()
    print(f"{name:<12} largest bin 40+ bins (1250 Hz) away, relative to the peak: {far:.1e}")
```

Expected output:

```text
DFT matrix vs numpy FFT:      True
recursive radix-2 vs numpy:   True
rectangular  largest bin 40+ bins (1250 Hz) away, relative to the peak: 4.7e-03
Hann         largest bin 40+ bins (1250 Hz) away, relative to the peak: 5.0e-06
```

The Hann window pushes the far-away leakage down by orders of magnitude, which is why STFTs use it.

### Step 3: the STFT, checked twice

We use a chirp, a tone whose frequency rises from 300 Hz to 3,000 Hz in one second, so the right answer is known: at time t the frequency is 300 + 2700 t.

```python
import scipy.signal as sg

sr = 8000
chirp = au.linear_chirp(300, 3000, 1.0, sr)
spec = au.stft(chirp, n_fft=256, hop=128)
print("STFT shape (frames, bins):", spec.shape)

_, _, z = sg.stft(chirp, sr, window="hann", nperseg=256, noverlap=128, boundary=None, padded=False)
print("matches scipy.signal.stft (after its 1/sum(w) scaling):", np.allclose(z.T * au.hann_window(256).sum(), spec, atol=1e-9))
t = torch.stft(torch.tensor(chirp), 256, 128, window=torch.hann_window(256, dtype=torch.float64), center=False, return_complex=True)
print("matches torch.stft:", np.allclose(t.T.numpy(), spec, atol=1e-9))

ridge = np.abs(spec).argmax(1) * sr / 256
centre_time = (np.arange(len(spec)) * 128 + 128) / sr
truth = 300 + 2700 * centre_time
print(f"largest gap between spectrogram ridge and true frequency: {np.abs(ridge - truth).max():.2f} Hz (bin spacing {sr / 256} Hz)")
```

Expected output:

```text
STFT shape (frames, bins): (61, 129)
matches scipy.signal.stft (after its 1/sum(w) scaling): True
matches torch.stft: True
largest gap between spectrogram ridge and true frequency: 15.25 Hz (bin spacing 31.25 Hz)
```

The ridge follows the true frequency to within half a bin; the only error is the frequency grid.

### Step 4: time versus frequency resolution

Two tones at 300 and 340 Hz are 40 Hz apart. With 64-sample frames, the bins are 125 Hz apart; with 512-sample frames, 15.6 Hz.

```python
two = au.sine(300, 1, sr) + au.sine(340, 1, sr)
for n_fft in (64, 512):
    mag = np.abs(au.stft(two, n_fft, n_fft // 2)).mean(0)
    peaks = sg.find_peaks(mag, height=0.2 * mag.max())[0]
    print(f"n_fft={n_fft:<4} bin spacing {sr / n_fft:7.2f} Hz  frame {1000 * n_fft / sr:5.1f} ms  peaks found at {(peaks * sr / n_fft).round(1).tolist()} Hz")
```

Expected output:

```text
n_fft=64   bin spacing  125.00 Hz  frame   8.0 ms  peaks found at [375.0] Hz
n_fft=512  bin spacing   15.62 Hz  frame  64.0 ms  peaks found at [296.9, 343.8] Hz
```

### Step 5: the mel filterbank and log-mel spectrogram

```python
print("mel(1000 Hz) =", round(float(au.hz_to_mel(1000.0)), 2), "| round trip of 1000 Hz:", round(float(au.mel_to_hz(au.hz_to_mel(1000.0))), 6))

fb = au.mel_filterbank(sr=8000, n_fft=256, n_mels=8)
print("filterbank shape:", fb.shape, "| largest weight:", fb.max().round(3))
centres = [np.average(np.arange(129) * 8000 / 256, weights=row) for row in fb]
print("filter centres (Hz):", np.round(centres).astype(int).tolist())
print("bins covered by each filter:", (fb > 0).sum(1).tolist())
```

Expected output:

```text
mel(1000 Hz) = 999.99 | round trip of 1000 Hz: 1000.0
filterbank shape: (8, 129) | largest weight: 0.994
filter centres (Hz): [178, 385, 640, 956, 1347, 1829, 2424, 3161]
bins covered by each filter: [11, 14, 18, 23, 28, 34, 42, 51]
```

Centres are close together at low frequencies and far apart at high ones, and the number of FFT bins per filter grows from 11 to 51: high frequencies are averaged over many bins. (The largest weight is below 1 only because no FFT bin lands exactly on a triangle's peak.)

Now a log-mel spectrogram of a short synthetic "utterance" of three tones, and what it looks like in numbers: the loudest mel band per frame.

```python
rng = np.random.default_rng(0)
utt = au.make_utterance([0, 3, 5], rng)          # tones at 400, 1400 and 2600 Hz with silence between
lm = au.log_mel_spectrogram(utt, au.SR, n_fft=200, hop=80, n_mels=20)
print("log-mel shape (frames, mel bands):", lm.shape, "| frames per second:", au.SR // 80)
band = lm.argmax(1)
runs = [(int(b), sum(1 for _ in grp)) for b, grp in __import__("itertools").groupby(band)]
print("loudest mel band per run of frames (band, frames):", runs)
```

Expected output:

```text
log-mel shape (frames, mel bands): (52, 20) | frames per second: 100
loudest mel band per run of frames (band, frames): [(18, 1), (4, 15), (19, 1), (11, 17), (18, 1), (17, 1), (19, 1), (16, 14), (18, 1)]
```

Three plateaus at bands that rise with the tone frequency. The short runs between them are frames in the gaps, where noise decides the loudest band.

### Step 6: MFCCs and what truncation keeps

We build two vowel-like sounds, each a stack of harmonics of a 120 Hz pitch whose amplitudes follow two resonance peaks (formants). Reconstructing a log-mel frame from its first k DCT coefficients shows how much of its shape a few coefficients keep.

```python
def vowel_like(f0, formants, dur=0.5, sr=8000, bw=150):
    t = np.arange(int(dur * sr)) / sr
    x = np.zeros_like(t)
    for h in range(1, int(sr / 2 / f0)):
        amp = sum(np.exp(-0.5 * ((h * f0 - f) / bw) ** 2) for f in formants) + 0.01
        x += amp * np.sin(2 * np.pi * h * f0 * t)
    return x / np.abs(x).max()

c20 = au.dct_matrix(20, 20)
print("DCT matrix is orthonormal:", np.allclose(c20 @ c20.T, np.eye(20)))
print(f"{'vowel':<6} {'spread':>7} " + " ".join(f"k={k:<2} rms err" for k in (4, 8, 13, 20)))
for name, formants in (("ah", (700, 1200)), ("ee", (300, 2300))):
    frame = au.log_mel_spectrogram(vowel_like(120, formants), 8000, 256, 128, 20).mean(0)
    errs = []
    for k in (4, 8, 13, 20):
        ck = au.dct_matrix(20, k)
        errs.append(np.sqrt(((ck.T @ (ck @ frame) - frame) ** 2).mean()))
    print(f"{name:<6} {frame.std():7.2f} " + " ".join(f"{e:12.3f}" for e in errs))
print("first four MFCCs, ah:", au.mfcc(au.log_mel_spectrogram(vowel_like(120, (700, 1200)), 8000, 256, 128, 20).mean(0)[None], 13)[0, :4].round(1).tolist())
print("first four MFCCs, ee:", au.mfcc(au.log_mel_spectrogram(vowel_like(120, (300, 2300)), 8000, 256, 128, 20).mean(0)[None], 13)[0, :4].round(1).tolist())
```

Expected output:

```text
DCT matrix is orthonormal: True
vowel   spread k=4  rms err k=8  rms err k=13 rms err k=20 rms err
ah        3.74        0.939        0.409        0.180        0.000
ee        3.50        2.674        0.900        0.197        0.000
first four MFCCs, ah: [0.8, 3.9, -14.0, -7.2]
first four MFCCs, ee: [3.6, 5.7, 7.8, 3.0]
```

Thirteen coefficients reproduce the 20 log-mel values to within about 0.2 (the spread of the values is about 3.5), and all 20 reproduce them exactly. The coefficients themselves are what a classifier would use; they differ clearly between the two vowels.

### Step 7: the CTC loss, checked against brute force

First a tiny case small enough to enumerate every path: T = 6 frames, 3 classes (blank, 1, 2).

```python
torch.manual_seed(0)
lp = torch.log_softmax(torch.randn(6, 3), dim=-1)
print(f"{'target':<10} {'forward algorithm':>18} {'sum over 729 paths':>20}")
for target in ([1], [1, 2], [1, 1], [2, 1, 2]):
    print(f"{str(target):<10} {au.ctc_loss(lp, target).item():18.6f} {au.ctc_brute_force(lp, target).item():20.6f}")
```

Expected output:

```text
target      forward algorithm   sum over 729 paths
[1]                  4.552804             4.552804
[1, 2]               2.989655             2.989655
[1, 1]               3.696402             3.696403
[2, 1, 2]            1.608851             1.608851
```

The forward algorithm touches about T·(2L+1) cells; the brute force touches C^T = 729 paths, and would need more paths than atoms in the universe for a 10-second utterance.

A repeated label needs a blank between its two copies:

```python
lp3 = torch.log_softmax(torch.randn(3, 3), dim=-1)
print("target [1, 1] in 3 frames: only the path (1, blank, 1) works")
print("  CTC loss:", round(au.ctc_loss(lp3, [1, 1]).item(), 6), " -log p(1, blank, 1):", round(-(lp3[0, 1] + lp3[1, 0] + lp3[2, 1]).item(), 6))
print("target [1, 1] in 2 frames is impossible; loss is astronomically large:", au.ctc_loss(lp3[:2], [1, 1]).item() > 1e20)
print("number of valid alignments of [1, 2] in 5 frames (3 classes), by enumeration:",
      sum(1 for p in __import__("itertools").product(range(3), repeat=5) if au.ctc_collapse(list(p)) == [1, 2]))
```

Expected output:

```text
target [1, 1] in 3 frames: only the path (1, blank, 1) works
  CTC loss: 2.469969  -log p(1, blank, 1): 2.469969
target [1, 1] in 2 frames is impossible; loss is astronomically large: True
number of valid alignments of [1, 2] in 5 frames (3 classes), by enumeration: 35
```

### Step 8: train a tiny speech recognizer with CTC

The toy "language" has six symbols; each is a tone of a different frequency (400 to 2,600 Hz), lasting 80 to 160 ms with 30 to 60 ms of silence between symbols, plus noise. An utterance is two to four symbols. The model sees log-mel frames, 100 per second, and must output the symbol sequence with no frame-level labels. The network is a bidirectional GRU (see [9.3](../../09-architectures/03-rnns-and-lstms/README.md)) followed by a linear layer. We train with our own CTC loss.

```python
import time

train_x, train_y = au.make_dataset(300, seed=0)
test_x, test_y = au.make_dataset(100, seed=1)
mean, std = torch.cat(train_x).mean(0), torch.cat(train_x).std(0)
print("example utterance:", train_x[0].shape[0], "frames for labels", train_y[0])

torch.manual_seed(0)
model = au.TinyCTC(hidden=32)
start = time.time()
losses = au.train_ctc(model, train_x, train_y, steps=300, lr=0.02)
print(f"loss per label: {losses[0]:.2f} -> {losses[100]:.3f} -> {losses[-1]:.4f}   (trained in {time.time() - start:.0f} s; time varies)")
print("label error rate, train:", round(au.label_error_rate(model, train_x[:100], train_y[:100], mean, std), 3))
print("label error rate, test :", round(au.label_error_rate(model, test_x, test_y, mean, std), 3))
```

Expected output:

```text
example utterance: 60 frames for labels [4, 4, 2, 2]
loss per label: 26.58 -> 0.424 -> 0.0028   (trained in 17 s; time varies)
label error rate, train: 0.0
label error rate, test : 0.0
```

Now look at what the model emits for one test utterance: the per-frame argmax path, and its collapse.

```python
with torch.no_grad():
    lp_test = model(((test_x[0] - mean) / std)[None])[0]
path = lp_test.argmax(-1).tolist()
print("per-frame argmax (0 = blank):")
print("".join(str(p) if p else "." for p in path))
print("collapsed:", au.ctc_greedy_decode(lp_test), "| reference:", test_y[0])
```

Expected output:

```text
per-frame argmax (0 = blank):
..444..........555...............66.................
collapsed: [4, 5, 6] | reference: [4, 5, 6]
```

The model has learned to emit each symbol on a few frames of its tone (the loss does not care which ones) and blank elsewhere. This "peaky" behaviour is typical of CTC models.

## Use it

We already compared against SciPy and PyTorch's STFT. The CTC loss has a standard implementation in `torch.nn.CTCLoss`; it expects log-probabilities shaped (T, batch, C), padded targets, and the true input and target lengths. We compare per-sequence losses and gradients on a padded batch with different lengths.

```python
g = torch.Generator().manual_seed(0)
logits = torch.randn(4, 12, 5, generator=g, requires_grad=True)          # (batch, T, C)
targets = torch.tensor([[1, 2, 3], [4, 4, 0], [2, 0, 0], [1, 3, 1]])        # padded with 0
in_len, tg_len = torch.tensor([12, 10, 7, 12]), torch.tensor([3, 2, 1, 3])

mine = au.ctc_loss_batch(torch.log_softmax(logits, -1), targets, in_len, tg_len)
ref = torch.nn.CTCLoss(blank=0, reduction="none")(torch.log_softmax(logits, -1).transpose(0, 1), targets, in_len, tg_len)
print("per-sequence losses mine :", mine.detach().numpy().round(4))
print("per-sequence losses torch:", ref.detach().numpy().round(4))
g1, = torch.autograd.grad(mine.sum(), logits)
g2, = torch.autograd.grad(torch.nn.CTCLoss(blank=0, reduction="none")(torch.log_softmax(logits, -1).transpose(0, 1), targets, in_len, tg_len).sum(), logits)
print("largest gradient difference:", (g1 - g2).abs().max().item() < 1e-5)
```

Expected output:

```text
per-sequence losses mine : [14.799  10.9593  7.0843 10.7032]
per-sequence losses torch: [14.799  10.9593  7.0843 10.7032]
largest gradient difference: True
```

For real recognition you would not train from scratch on tones. The usual route is a pretrained model; the snippet below is optional, needs a download, and its API may change (as of 2026):

```python
# no-run
# Optional: pretrained speech recognition with the Hugging Face pipeline (downloads weights).
# from transformers import pipeline
# asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
# print(asr("speech.wav")["text"])
```

Whisper takes 80-channel log-mel features computed from 16 kHz audio with a 25 ms window and a 10 ms hop, over 30-second segments, which is the same kind of front end you built in Steps 3 to 5, with different numbers. Its decoder generates text autoregressively, so it does not use CTC; fine-tuned wav2vec 2.0 models do.

## Common mistakes

- **Mixing up the axes.** Spectrograms here have shape (frames, bins). `scipy.signal.stft` returns (bins, frames), and `torch.stft` too; transpose before you compare, and before you feed a Conv or RNN.
- **Forgetting the scaling and window convention when comparing STFTs.** SciPy divides by the window sum by default; `get_window` and `torch.hann_window` give a *periodic* Hann window while `numpy.hanning` gives a symmetric one. Differences of a few percent are almost always this.
- **Taking log(0).** A silent frame has zero energy in some bands. Add a small floor (here 1e-10) inside the log.
- **Computing statistics on the test set.** Feature normalization (the mean and std in Step 8) must come from the training set.
- **Using `-inf` in a hand-written CTC.** `logsumexp` over all-`-inf` entries gives NaN gradients. Use a very negative finite number, or `torch.nn.CTCLoss(zero_infinity=True)`.
- **Too few frames for the label.** CTC needs T ≥ L + (number of adjacent repeats). With a large downsampling factor in the encoder, short utterances with long transcripts become impossible and give infinite loss.
- **Treating best-path decoding as exact.** The argmax path is cheap and often good, but the most probable label sequence sums over all paths; beam search with a language model does better in practice.

## Summary

- Sampling at sr Hz represents frequencies up to sr/2 only; higher tones alias to |f − sr·round(f/sr)|.
- The DFT costs O(n²) by definition and O(n log n) with the FFT; windowing a frame with a Hann window reduces spectral leakage.
- An STFT with n_fft samples per frame has bins sr/n_fft Hz apart and frames n_fft/sr seconds long; the product is 1, so you cannot have both fine time and fine frequency.
- A mel filterbank (triangles equally spaced on the mel scale) followed by a log gives the log-mel spectrogram; a DCT of it truncated to about 13 coefficients gives MFCCs, which keep the spectral envelope.
- CTC sums over all alignments that collapse to the label sequence with a forward dynamic program in O(T·L); repeats need a blank in between, and the result matches brute force and `torch.nn.CTCLoss`.
- With CTC, a small recurrent network can learn to read a toy tone language with no frame-level labels.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Fourier, J. (1822). *Théorie analytique de la chaleur*. Paris: Firmin Didot.
- Nyquist, H. (1928). Certain topics in telegraph transmission theory. *Transactions of the American Institute of Electrical Engineers*, 47(2), 617-644.
- Cooley, J. W., Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier series. *Mathematics of Computation*, 19(90), 297-301.
- Shannon, C. E. (1949). Communication in the presence of noise. *Proceedings of the IRE*, 37(1), 10-21.
- Stevens, S. S., Volkmann, J., Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch. *Journal of the Acoustical Society of America*, 8(3), 185-190.
- Davis, S. B., Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. IEEE Transactions on Acoustics, Speech, and Signal Processing 28(4), 357-366.
- Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural nets. ICML 2006.
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2022). Robust speech recognition via large-scale weak supervision. arXiv:2212.04356.
- Baevski, A., Zhou, H., Mohamed, A., Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. NeurIPS 2020. arXiv:2006.11477.
- Graves, A. (2012). Supervised sequence labelling with recurrent neural networks, chapter 7. Springer.
