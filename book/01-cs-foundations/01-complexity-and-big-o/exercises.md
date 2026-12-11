# Exercises: 1.1 Complexity and Big-O

Solutions are in [`solutions/bigo_solutions.py`](solutions/bigo_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: prove a bound.** Show that 5n² + 3n + 7 = O(n²) by finding explicit constants c and n0. Then show it is *not* O(n).
2. **Easy: classify.** Give the worst-case Big-O of each, in terms of n = `len(a)`:
   (a) `a[0] + a[-1]`, (b) `sum(a)`, (c) `[x for x in a if x in a]`, (d) `sorted(a)[len(a) // 2]`.
3. **Medium: fix a quadratic.** Write `has_duplicates(items)` that returns True if any value appears twice, in O(n) average time. Explain why it is O(n) on average and why the pair-comparison version is Θ(n²).
4. **Medium: two-sum.** Write `two_sum(nums, target)` returning indices `(i, j)` with `i < j` and `nums[i] + nums[j] == target`, or `None`. It must run in O(n) average time, not O(n²).
5. **Hard: predict from measurements.** Write `estimate_exponent(sizes, times)` that, given run times at several sizes, estimates k in time ≈ C·n^k by fitting a straight line to log(time) against log(n). Test it on the step counts of `count_duplicate_pairs`: it should return a value close to 2.
