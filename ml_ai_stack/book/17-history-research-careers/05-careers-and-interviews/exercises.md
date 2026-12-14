# Exercises: 17.5 Careers, portfolios, and interviews

Solutions are in [`solutions/careers_solutions.py`](solutions/careers_solutions.py): the code is checked by the tests and the written answers are in its docstring. Time yourself on the coding ones and talk through them aloud.

1. **Easy: rank the roles.** Write `rank_roles(completed_parts)` that returns the roles sorted by the fraction of their core parts you have completed, highest first, ties by name, using `ROLES` from `careers_map`. Try it for someone who has finished Parts 1 to 3 and Part 5.
2. **Easy (written): fix a README.** A project README begins "Tech stack: Python, scikit-learn, Docker, AWS" and then shows one accuracy number of 98.2% with no other detail. List what is wrong and rewrite its first paragraph.
3. **Medium: running median.** Write a class `MedianStream` with `add(x)` and `median()` that handles a stream in O(log n) per insert and O(1) per query. Hint: two heaps. Test it against `statistics.median` on random data.
4. **Medium: power of a test.** Write `ab_power(n_per_group, p1, p2, alpha)` returning the power of the two-proportion z-test for a given sample size, the inverse of `ab_sample_size`. Check that `ab_power(ab_sample_size(0.10, 0.02), 0.10, 0.12)` is about 0.8, and find how much power remains with a quarter of that sample.
5. **Hard: weighted reservoir.** Write `weighted_reservoir(stream, weights, k, rng)` for sampling k items without replacement with probability related to weights, in one pass (Efraimidis and Spirakis's A-Res: key = u^(1/w), keep the k largest keys). Check that with k = 1 each item is chosen with probability proportional to its weight.
6. **Hard (written): an ML design question.** Outline, using the template of the chapter, a system that flags fraudulent listings on an online marketplace. Cover the metric, how labels arrive and what biases they carry, a baseline, serving constraints, evaluation and monitoring, and one feedback loop that can hurt you.
