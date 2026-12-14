# Exercises: 15.4 Encoding and schema evolution

Solutions are in [`solutions/encoding_evolution_solutions.py`](solutions/encoding_evolution_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: how many bytes?** Write `varint_size(n)`, the number of bytes a varint takes, without encoding. How many bytes does 1337 need? And −1 as a plain integer, versus −1 after zigzag? Why does that make zigzag worth having?
2. **Easy: JSON's limits.** Write `base64_size(n_bytes)` and `safe_json_integer(n)` (true if n survives a round trip through a double). How much bigger is 1,000 bytes of binary data in base64? Is 2**53 + 1 safe? What would you do for a 64-bit identifier?
3. **Medium: classify the change.** Write `classify_change(old, new)` for Avro style schemas, returning `'full'`, `'backward'`, `'forward'` or `'none'`. Classify v1 to v2, v2 to v3 and v3 to v4 of the chapter's Person schema, and say what rollout order each allows.
4. **Medium: guarding field numbers.** Write `pb_field_number_problems(old, new)` for tagged schemas: report any number whose name or kind changed, and any new required field. Show that it flags the `age`-reuses-2 change from Step 5 and accepts removing a field while keeping the remaining numbers.
5. **Hard: a rolling upgrade.** Write `rolling_upgrade_failures(old, new, upgraded, n_servers, messages, seed)`: messages go between random servers, each writing with its own schema and reading with its own. Show that v1 to v2 never fails, and that for v2 to v3 the failure rate is close to (old fraction) × (new fraction). What release plan avoids the failures?
