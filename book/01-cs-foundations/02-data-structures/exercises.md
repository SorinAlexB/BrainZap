# Exercises: 1.2 Core data structures

Solutions are in [`solutions/dstructs_solutions.py`](solutions/dstructs_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: a stack at work.** Write `balanced(text)` that returns True when every `(`, `[` and `{` in `text` is closed by the matching bracket in the right order, ignoring all other characters. `"f(x[0]) {}"` is balanced; `"(]"` and `"(("` are not. Use a Python list as a stack. What is the running time?
2. **Easy: a different growth factor.** A dynamic array grows by a factor of 1.5 instead of 2 (round the new capacity up). Show that n appends still cost O(n) copies in total, and estimate the constant. Then check your estimate by modifying `DynamicArray` and counting.
3. **Medium: an LRU cache.** Write a class `LRUCache(capacity)` with `get(key)` (return the value or `None`) and `put(key, value)`. When a `put` would exceed the capacity, evict the *least recently used* key, where both `get` and `put` count as a use. Both operations must be O(1) on average. Hint: a Python `dict` remembers insertion order, and deleting then re-inserting a key moves it to the end.
4. **Medium: merge k sorted lists.** Write `merge_sorted(lists)` that merges k sorted lists with N items in total into one sorted list in O(N log k) time, using a heap of size at most k. Compare against `heapq.merge`.
5. **Hard: running median.** Write a class `RunningMedian` with `add(x)` and `median()`, where `add` is O(log n) and `median` is O(1). Hint: keep the smaller half of the numbers in a max-heap and the larger half in a min-heap, and keep their sizes within one of each other. This is how you track a median over a stream of training losses without storing them in sorted order.
