# Exercises: 10.15 Machine translation

Solutions are in [`solutions/translation_solutions.py`](solutions/translation_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the brevity penalty.** Write `brevity_penalty(c, r)`. Show with an example why BLEU without it would reward a system that outputs only two words it is sure of.
2. **Easy: smoothed sentence BLEU.** Write `sentence_bleu_smoothed(h, r)` with add-one smoothing of the n-gram precisions for n > 1. Compare it with unsmoothed BLEU on the scrambled sentence of step 5.
3. **Medium: is the improvement real?** Write `paired_bootstrap(h1, h2, refs, n)` that resamples the test set and returns how often system 1 beats system 2. Apply it to beam search against greedy decoding from step 4.
4. **Medium: tagged back-translation.** Write `tag_synthetic(pairs)` that prefixes synthetic sources with a `<bt>` token. Retrain the back-translation model of step 6 with tagged synthetic pairs and compare BLEU. Why might telling the model which inputs are synthetic help?
5. **Hard: symmetric alignment.** Train Model 1 in both directions and write `symmetric_alignment(t_ef, t_fe, e_sent, f_sent)` that keeps only the links both directions agree on. Measure precision and recall against the gold alignments, and explain the trade-off.
