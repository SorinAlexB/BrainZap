# Exercises: 5.8 Big data tools

Solutions are in [`solutions/bigdata_solutions.py`](solutions/bigdata_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: which aggregates decompose?** For each of sum, mean, maximum, variance, median, number of distinct users and the top three values, say whether it can be computed from per-batch summaries, and give the summary and the merge rule. Why does the median of per-batch medians fail?
2. **Easy: one pass.** Write `streaming_min_max_mean(batches)` that returns the minimum, maximum and mean of a column given an iterable of arrays, holding one array at a time. Run it over the record batches of the chapter's dataset and compare with pandas.
3. **Medium: top three per group in SQL.** With DuckDB, write a query returning for each country its three users with the largest total `amount`, using a window function over a grouped subquery. Check it against a pandas `groupby`/`nlargest`. Why must the window's `ORDER BY` include a tiebreaker?
4. **Medium: average of averages.** Implement `mean_by_key_mapreduce` (using `mini_mapreduce`, safe to combine) and `average_of_averages` (each mapper averages locally over a contiguous chunk, the reducer averages the averages). On unevenly sized chunks, show that the second is wrong and the first matches pandas.
5. **Hard: external sort.** Write `external_sort(values, run_size)` that sorts more numbers than `run_size` using sorted runs written to disk (`np.save`) and a k-way merge with `heapq.merge`. Verify against `np.sort` on a million numbers with a run size of 50,000, and say how many runs were created.
