# Exercises: 5.7 File formats and data pipelines

Solutions are in [`solutions/file_formats_solutions.py`](solutions/file_formats_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: dictionary sizes.** How many bits per value does dictionary encoding need for 2, 5, 256 and 257 distinct values? About how many bytes do the codes of a 10-million-row column with 300 distinct values take, before any further compression?
2. **Easy: choose a sort order.** Most queries on the event table filter on one `country` and a date range. You can sort the Parquet file by (`country`, `ts`) or by (`ts`, `country`). Which helps row-group skipping more for those queries, and what do you give up?
3. **Medium: detect CSV damage.** Write `csv_roundtrip_damage(df)` that writes `df` to CSV in memory, reads it back with plain `pd.read_csv`, and returns the sorted list of columns whose dtype or values changed. On the event table it should report `ts` and `zip`.
4. **Medium: delta encoding.** Sorted timestamps are large numbers but small steps. Write `delta_encode(values)` returning the first value and the list of differences, and `delta_decode`. For the event table's `ts` column as integer seconds, compare the bits needed for the largest raw value and for the largest difference.
5. **Hard: parallel waves.** Tasks with no dependency between them can run at the same time. Write `execution_waves(deps)` that takes `{task: set_of_dependencies}` and returns a list of sets: wave 0 holds tasks with no dependencies, wave k holds tasks whose dependencies all lie in earlier waves. Raise `ValueError` on a cycle. Check it against `graphlib.TopologicalSorter`'s `get_ready`/`done` loop.
