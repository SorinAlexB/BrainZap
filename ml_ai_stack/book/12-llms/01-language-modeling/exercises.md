# Exercises: 12.1 Language modeling from n-grams to neural nets

Solutions are in [`solutions/ngram_lm_solutions.py`](solutions/ngram_lm_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: smoothing by hand.** The vocabulary is {a, b, c}. In the training text, "a" is followed by "b" three times and by "c" once. Compute the add-1 probabilities P(a|a), P(b|a), P(c|a), check that they sum to 1, and give the perplexity of the two-character text "ab" when you score only the second character. Then write `perplexity_from_probs(probs)` that turns a list of per-symbol probabilities into a perplexity.
2. **Easy: units.** A character model reports a validation loss of 1.5 nats per character. What is that in bits per character, and what is the perplexity? Show that a uniform model over V symbols has perplexity exactly V.
3. **Medium: tune k.** Write `best_k(train, val, n, ks)` that returns the add-k value with the lowest validation perplexity and that perplexity. Why must the test text not be used here?
4. **Medium: interpolation.** Write `InterpolatedNGram(lambdas)` that mixes the 1-gram, 2-gram, ..., n-gram models: P(c|h) = Σ_j λ_j P_j(c|h), with λ_j ≥ 0 summing to 1. Show that the mixture is a proper distribution, and find weights for orders 1 to 5 that beat the best single 4-gram (validation PPL 5.22) on the chapter's text. Why does mixing in short contexts help long ones?
5. **Hard: compare across tokenizers.** Model A is character-level with loss 1.60 nats per character. Model B uses a subword tokenizer that turns the same 30,000-character text into 9,000 tokens and has loss 4.9 nats per token. Write `bits_per_char(nll_nats_per_token, n_tokens, n_chars)` and decide which model is better. Why is comparing 1.60 with 4.9 directly meaningless?
