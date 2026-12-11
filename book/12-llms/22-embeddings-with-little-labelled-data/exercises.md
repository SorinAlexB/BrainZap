# Exercises: 12.22 Embedding models with little or no labelled data

Solutions are in [`solutions/low_label_solutions.py`](solutions/low_label_solutions.py) and are checked by the tests. Try each one before you look. The chapter code is importable as `low_label_embed`.

1. **Easy: the deletion rate.** Write `deletion_rate(before, after)` that returns the fraction of ordinary tokens (everything except `[PAD]`, `[CLS]` and `[SEP]`) removed by `delete_tokens`. Check that with ratio 0.6 on 2,000 encoded sentences it is close to 0.6, and say why it is not exactly 0.6.
2. **Easy: never delete everything.** Write `keeps_one_token(before, after)` that checks every row which had an ordinary token still has one after deletion. Run it with ratio 0.95 and explain why TSDAE needs the guarantee.
3. **Medium: the single-vector bottleneck.** Write `decoder_memory_shape(model, ids)` returning the shape of the memory the TSDAE decoder attends to. Confirm it is (batch, 1, d), and explain what would change if the memory were the full token sequence of the encoder instead.
4. **Medium: a mixed silver sampler.** Write `mixed_pairs(emb, n_random, k)` that returns random pairs plus k-nearest-neighbour pairs with duplicates removed (the pair (i, j) and (j, i) count as the same). Check that the result has no duplicate and contains every neighbour pair at least once up to reversal.
5. **Hard: why dropout matters for SimCSE.** Write `simcse_loss_pair(model, ids)` returning the loss of one batch with dropout active and with dropout off (eval mode, so both views are identical). Explain the numbers: what is the loss when the two views are identical, and why would training on that signal be useless?
