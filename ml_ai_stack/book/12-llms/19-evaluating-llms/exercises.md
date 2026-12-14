# Exercises: 12.19 Evaluating LLMs

Solutions are in [`solutions/eval_solutions.py`](solutions/eval_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: pass@k by hand.** A model wrote n = 5 programs for a problem and c = 2 passed the tests. Compute pass@3 by counting subsets, then compute the plug-in estimate 1 − (1 − c/n)^3. Which is larger, and why must the plug-in be biased in that direction?
2. **Easy: EM and F1 by hand.** The gold answer is "a red car". Give exact match and token F1 for the predictions "the red car" and "red sports car". Which normalisation step decides the first?
3. **Medium: compare tokenizers fairly.** Write `bits_per_byte(total_nll_nats, text)`. Two models score the same 1,000-character ASCII text; model A uses 250 tokens and has perplexity 40 per token, model B uses 400 tokens and has perplexity 20 per token. Which one is better, and by how much in bits per byte?
4. **Medium: a both-orders judge.** Write `both_orders_record(verdicts)` that turns pairs (A wins when shown first, A wins when shown second) into win, tie and loss rates for A, where a split verdict is a tie. Why must the tie rate on identical answers be compared with 50% (what an unbiased judge that is unsure between the two would give) rather than with 0, and what does a rate far above 50% tell you?
5. **Hard: prove it, then check it.** Prove that the pass@k estimator is unbiased: E over c ~ Binomial(n, p) of 1 − C(n − c, k)/C(n, k) equals 1 − (1 − p)^k. Write `exercise5_unbiasedness_gap(p, n, k)` that evaluates the expectation exactly and returns its distance from 1 − (1 − p)^k. Hint: draw n independent samples, then pick k of them at random.
