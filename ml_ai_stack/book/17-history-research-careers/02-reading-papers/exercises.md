# Exercises: 17.2 How to read a paper

Written answers and code are in [`solutions/paperstats_solutions.py`](solutions/paperstats_solutions.py); the code is checked by the tests. Try each one first.

1. **Easy: an interval for a reported number.** A paper reports 87.5% accuracy on a test set of 400 examples. Write `reported_ci(accuracy_percent, n)` that returns the 95% Wilson interval in percent. Is a claimed 2-point gain over a baseline at 85.5% on the same set plausible noise?
2. **Easy (written): the first pass.** Pick a paper you know from this book (for example the Transformer paper) and spend ten minutes on pass 1 only. Write the five Cs in one line each, and name the table or figure that would have to show the claimed contribution.
3. **Medium: a paired test from arrays.** Write `mcnemar_from_arrays(correct_a, correct_b)` that takes two boolean arrays of per-example correctness and returns the exact McNemar p-value. Check it against `mcnemar_exact` on a case you build with `outcomes_from_counts`.
4. **Medium: does the interval do what it says?** Write `wilson_coverage(p, n)` that simulates many experiments with true accuracy p, and returns the fraction whose Wilson interval contains p. Try n = 20 and n = 2000. How close to 95% is it?
5. **Hard: best of k seeds.** Write `best_of_k_inflation(k)` (it is also in `paperstats`) from scratch using a simulation, and find the smallest k for which reporting the best of k runs gives an average advantage of at least 0.5 points when the seed standard deviation is 0.5 points. Then explain which of the checks in the chapter would catch this in a paper.
6. **Hard (written): three passes on a claim.** Take a paper with a headline improvement of about one point. Do all three passes and write down, after each, what you now know that you did not before. After pass 2, which statistic from this chapter could you compute from the table alone, and which needs the authors' per-example outputs?
