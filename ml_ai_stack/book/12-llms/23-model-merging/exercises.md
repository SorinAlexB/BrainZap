# Exercises: 12.23 Model merging

Solutions are in [`solutions/merging_solutions.py`](solutions/merging_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: task arithmetic by hand.** The base has weights θ₀ = (1, 2, 3). Fine-tune A gives θ_A = (2, 2, 1) and fine-tune B gives θ_B = (1, 4, 3). Write the two task vectors, then compute the plain average of the two fine-tuned models and the task-arithmetic merge θ₀ + 0.5 (τ_A + τ_B). Why are they equal here, and when would they differ?
2. **Easy: the shrinking midpoint.** Two weight vectors of length 3 are at an angle of 90 degrees. What is the length of their linear midpoint and of their SLERP midpoint? Write `linear_midpoint_length(norm, angle)` for two vectors of equal length and check it against `cos(angle/2) * norm`.
3. **Medium: TIES by hand.** For the vectors (4, 1, 0, −2), (−1, 2, 0, −4) and (−1, 3, 5, 2), run trim (keep the top half by magnitude, per vector), sign election and the disjoint mean. Write `ties_by_hand()` that returns the merged vector, and compare it with `ties_merge(vectors, keep=0.5)`.
4. **Medium: fold adapters into a weight.** Write `merged_weight(W, adapters)` that adds the updates of several LoRA adapters, given as tuples (B, A, alpha), to a base weight W, and check that it equals adding the concatenated adapter from `concat_lora`. Why does the result not depend on the order of the adapters?
5. **Hard: the cost of DARE.** For one entry v dropped with probability p and rescaled by 1/(1 − p), prove that the mean is v and that the variance is p v² / (1 − p). Write `dare_variance(v, p)` and check it against a Monte Carlo estimate. What does the formula say about why a drop rate of 0.99 breaks our toy network, and why large models may survive it?
