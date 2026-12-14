# Exercises: 12.11 Decoding and sampling

Solutions are in [`solutions/decoding_solutions.py`](solutions/decoding_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: by hand.** A model gives next-token probabilities [0.4, 0.3, 0.2, 0.1]. Write down the distribution you sample from with (a) top-p, p = 0.75, (b) top-k, k = 2, (c) min-p, p_base = 0.5. (d) Explain, using the ratio P_T(i) / P_T(top), why temperature → 0 gives greedy decoding and temperature → ∞ gives the uniform distribution.
2. **Easy: epsilon sampling.** Write `epsilon_filter(logits, eps)` that keeps every token whose probability is greater than `eps` (always keeping the most likely token) and sets the rest to −∞. This is the simplest "truncation sampling" rule studied by Hewitt, Manning and Liang (2022).
3. **Medium: temperature and entropy.** Write `entropy_at_temperature(logits, T)` returning the entropy (in nats) of softmax(logits / T). Check numerically that for non-constant logits it increases with T and approaches ln |V| as T grows.
4. **Medium: exact search.** Write `exhaustive_best(step_fn, prefix, n_new, vocab_size)` that scores every possible continuation and returns the most probable one with its log-probability. Use it to show that beam search with a large enough width finds the same answer on the toy table from Step 4, and count how many continuations you scored.
5. **Hard: no-repeat n-grams.** Write `no_repeat_ngram_filter(logits, seq, n)` that sets to −∞ every token that would complete an n-gram already present in `seq` (the `no_repeat_ngram_size` option of Hugging Face). Then explain in one sentence why this rule would be harmful for generating code.
