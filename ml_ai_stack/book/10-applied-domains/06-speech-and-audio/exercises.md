# Exercises: 10.6 Speech and audio

Solutions are in [`solutions/audio_solutions.py`](solutions/audio_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: aliasing.** Write `alias_frequency(freq, sr)` giving the frequency at which a real tone of `freq` Hz appears after sampling at `sr` Hz. Check it on 900 Hz at 1,000 Hz and 1,300 Hz at 1,000 Hz, then confirm against the FFT peak of a generated tone.
2. **Easy: frames and resolution.** Write `n_frames(n_samples, n_fft, hop)`, `bin_width_hz(sr, n_fft)` and `frame_seconds(sr, n_fft)`. Check `n_frames` against the shape of `frame_signal`, and show that bin width times frame duration is 1.
3. **Medium: normalized filterbank.** Many toolkits scale each mel triangle so its area is 1 (the "Slaney" normalization). Write `mel_filterbank_area_normalized(sr, n_fft, n_mels)`, verify the areas on a fine frequency grid, and explain what problem it solves.
4. **Medium: inverse STFT.** With a Hann window and hop = n_fft/2, write `istft_overlap_add(spec, n_fft, hop)` that reconstructs the signal from the STFT by overlap-adding the inverse FFT of each frame. Explain why it is exact in the interior and not at the two ends.
5. **Hard: counting CTC alignments.** Write `count_ctc_alignments(t_len, target)` using the CTC forward recursion with all output probabilities replaced by 1. Verify against enumeration for small cases, and show that for a uniform output distribution over C classes the CTC loss equals T·log C − log(count).
