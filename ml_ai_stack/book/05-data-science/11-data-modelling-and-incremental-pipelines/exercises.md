# Exercises: 5.11 Data modelling and incremental pipelines

Solutions are in [`solutions/data_modelling_solutions.py`](solutions/data_modelling_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: type 1 versus type 2.** Write `scd1_apply` (overwrite in place) and `versions_on(dim, key, day)` (the dimension as of a day). Count how many customers had a different plan on day 10 than today.
2. **Easy: size the lookback.** Write `max_delay_lookback(orders, quantile)`. What happens to the loaded revenue with a lookback one day shorter than the maximum delay?
3. **Medium: duplicates inside a batch.** A source sends the same order twice in one batch with different amounts (a correction). Write `dedupe_latest(df, key, order_col)` and explain why MERGE alone gives an undefined result when the batch has duplicate keys.
4. **Medium: compaction and vacuum.** Write `compact(table)` and `vacuum(table, keep_versions)` for the snapshot table. After vacuuming to one version, which reads fail, and why does this matter for the privacy delete of step 6?
5. **Discussion: contracts across teams.** The payments team wants to add a `refund` order type with a negative amount. Write the contract change, run the compatibility check, and list which downstream tables and features must change before it ships.
