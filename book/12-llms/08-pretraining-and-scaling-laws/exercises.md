# Exercises: 12.8 Pretraining and scaling laws

Solutions are in [`solutions/pretraining_solutions.py`](solutions/pretraining_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: compute.** Use C ≈ 6ND to compare Chinchilla (70 billion parameters, 1.4 trillion tokens) with Gopher (280 billion parameters, 300 billion tokens). How do their compute and their tokens per parameter compare?
2. **Easy: the rule of thumb.** A 1-billion-parameter model is trained at 20 tokens per parameter. How many tokens, and how many FLOPs? If your hardware sustains 10^14 FLOP/s, how many days is that (assume it for this exercise)?
3. **Medium: near-duplicates.** Exact deduplication misses documents that differ by a word. Write `dedup_near(docs, n=3, threshold=0.8)` that drops a document when the Jaccard similarity of its word 3-gram set with an already kept document is at least the threshold. Why do real pipelines use MinHash instead of comparing all pairs?
4. **Medium: extrapolate.** Write `exercise4_extrapolate(sizes, losses, new_size)` that fits L = a N^(-alpha) in log-log space and predicts the loss at a new size. Generate losses from L = 400 N^(-0.34) at N = 10^5, 10^6, 10^7 and check that it predicts N = 10^8 exactly. Then add a floor E = 1.7 to the generated data and see what the floor-free fit predicts. (Written: why can a floor not be fitted reliably from a few points?)
5. **Hard: derive the optimum.** Given L(N, D) = E + A N^(-alpha) + B D^(-beta) and 6ND = C, derive N_opt and D_opt, and write `isoflop_numeric(C)` that finds the minimising N on a fine grid. Check that it agrees with `chinchilla_optimal`. What exponent of C does N_opt have, and what must hold for N and D to scale equally?
