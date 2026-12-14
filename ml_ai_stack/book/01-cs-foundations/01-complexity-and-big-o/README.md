# 1.1 Complexity and Big-O

> Track: **Core** · Time: ~60 min · Prerequisites: [0.4 Python basics](../../00-start-here/04-python-basics/README.md)
>
> You will be able to: count the work an algorithm does, state its growth with Big-O, and predict whether code will finish on a dataset 1,000 times larger.

**Origin.** The O symbol was introduced by the number theorist Paul Bachmann in 1894 and popularized by Edmund Landau. Donald Knuth fixed its modern use in computer science, together with Ω and Θ, in a 1976 note ([Knuth 1976](#references)).

## Why this matters

A model that trains in 10 seconds on 10,000 rows can take 10 seconds or 11 days on 10 million rows. Which one depends on how the work grows with the input, not on how fast your laptop is. Machine learning is full of these choices: a k-nearest-neighbours search that compares every pair of points, attention in a Transformer that compares every token with every other token, a join between two tables. Big-O is the tool for seeing the cost before you pay it.

## Intuition

Count steps, not seconds. Seconds depend on the machine; the number of basic steps depends only on the algorithm and the input size, which we call **n**.

Three functions that answer "is the number `target` in this list?" in different ways:

- Look at every item: up to n steps.
- Look at every *pair* of items to also find duplicates: about n²/2 steps.
- If the list is sorted, repeatedly halve it (binary search): about log₂ n steps.

Double n and the first does twice the work, the second four times, the third one extra step. That ratio, not the exact count, is what Big-O captures.

## The idea, precisely

Let f(n) be the number of steps an algorithm takes on inputs of size n (usually in the worst case). We say

```text
f(n) = O(g(n))   if there are constants c > 0 and n0 such that
                 f(n) <= c * g(n)  for every n >= n0.
```

In words: beyond some size, f grows no faster than g, up to a constant factor. Two consequences do most of the work in practice:

1. **Constants drop.** 3n + 20 = O(n). Take c = 4 and n0 = 20: 3n + 20 ≤ 4n exactly when n ≥ 20.
2. **The biggest term wins.** n² + 100n = O(n²), because 100n ≤ n² once n ≥ 100, so n² + 100n ≤ 2n² for n ≥ 100.

Two related symbols:

- **Ω (Omega)** is a lower bound: f(n) = Ω(g(n)) if there are c > 0 and n0 with f(n) ≥ c·g(n) for every n ≥ n0.
- **Θ (Theta)** is a tight bound: both O and Ω hold. "Linear search is Θ(n) in the worst case" says its worst-case step count grows exactly linearly, up to constants.

People often say "O" when they mean Θ. In this book we say O for an upper bound and Θ when we claim the bound is tight.

The common classes, from slowest-growing (cheapest) to fastest-growing (most expensive):

| Class | Name | Example | Steps at n = 1,000,000 (rough) |
| --- | --- | --- | --- |
| O(1) | constant | read `a[i]`, dict lookup (average) | 1 |
| O(log n) | logarithmic | binary search | 20 |
| O(n) | linear | sum a list | 10⁶ |
| O(n log n) | linearithmic | good sorting algorithms | 2 × 10⁷ |
| O(n²) | quadratic | compare all pairs | 10¹² |
| O(2ⁿ) | exponential | try every subset | far more than atoms in the universe |

log₂ n is the number of times you can halve n before reaching 1 (2^k = n means k = log₂ n). log₂(1,000,000) ≈ 19.93, which is why binary search over a million items needs at most 20 comparisons.

## Build it

We will measure step counts directly, then check them against the formulas. The functions live in [`src/bigo.py`](src/bigo.py); here they are inline so you can run them.

### Step 1: three ways to search

```python
def linear_search(items: list, target: object) -> tuple[int, int]:
    """Return (index or -1, number of comparisons)."""
    steps = 0
    for i, x in enumerate(items):
        steps += 1
        if x == target:
            return i, steps
    return -1, steps


def binary_search(sorted_items: list, target: object) -> tuple[int, int]:
    """Items must be sorted ascending. Return (index or -1, comparisons)."""
    lo, hi, steps = 0, len(sorted_items) - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        steps += 1
        if sorted_items[mid] == target:
            return mid, steps
        if sorted_items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, steps


def count_duplicate_pairs(items: list) -> tuple[int, int]:
    """Compare every pair once. Return (number of equal pairs, comparisons)."""
    pairs, steps = 0, 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            steps += 1
            if items[i] == items[j]:
                pairs += 1
    return pairs, steps
```

### Step 2: count the steps as n grows

The worst case for searching is a target that is not there, so every function does its maximum work.

```python
print(f"{'n':>6} {'linear':>8} {'binary':>7} {'pairs':>10}")
for n in [10, 100, 1_000, 2_000]:
    data = list(range(n))
    _, lin = linear_search(data, -1)
    _, bis = binary_search(data, -1)
    _, prs = count_duplicate_pairs(data)
    print(f"{n:>6} {lin:>8} {bis:>7} {prs:>10}")
```

Expected output:

```text
     n   linear  binary      pairs
    10       10       3         45
   100      100       6       4950
  1000     1000       9     499500
  2000     2000      10    1999000
```

Read the table the way Big-O does. Going from 1,000 to 2,000 doubles linear (1000 → 2000), adds one step to binary search (9 → 10), and roughly quadruples pairs (499,500 → 1,999,000). The pair count is exactly n(n−1)/2, because each of the n items is compared with every later item once.

### Step 3: confirm the formulas

```python
import math

for n in [10, 100, 1_000, 2_000]:
    data = list(range(n))
    assert linear_search(data, -1)[1] == n
    assert count_duplicate_pairs(data)[1] == n * (n - 1) // 2
    # Binary search never needs more than floor(log2 n) + 1 comparisons.
    assert binary_search(data, -1)[1] <= math.floor(math.log2(n)) + 1
print("all formulas hold")
```

### Step 4: from steps to seconds

Steps predict time once you know roughly how long one step takes. Measure it once, then extrapolate.

```python
import time

n = 2_000
data = list(range(n))
t0 = time.perf_counter()
count_duplicate_pairs(data)
seconds = time.perf_counter() - t0
per_step = seconds / (n * (n - 1) / 2)

for big_n in [20_000, 1_000_000]:
    est = per_step * big_n * (big_n - 1) / 2
    print(f"all pairs at n={big_n:,}: about {est:,.0f} s")
```

On a typical laptop this prints a few seconds for 20,000 items and several hours for a million. Your exact numbers will differ; the 2,500× jump between the two lines will not, because (10⁶ / (2·10⁴))² = 50² = 2,500.

## Use it

You rarely write these loops yourself. You do need to know the cost of the tools you call. For Python's built-in types (average case, from the [CPython wiki](https://wiki.python.org/moin/TimeComplexity)):

| Operation | list | set / dict |
| --- | --- | --- |
| `x in c` | O(n) | O(1) average |
| append / add | O(1) amortized | O(1) average |
| insert at front | O(n) | n/a |
| `c[i]` / `d[key]` | O(1) | O(1) average |
| `sorted(c)` | O(n log n) | O(n log n) |

The most common real-world fix in this chapter's spirit: turn a list into a set before many membership tests.

```python
import time

n = 20_000
items = list(range(n))
queries = list(range(0, 2 * n, 2))        # half are present

t0 = time.perf_counter()
hits_list = sum(q in items for q in queries)          # O(n) per query -> O(n^2)
t_list = time.perf_counter() - t0

lookup = set(items)                                   # O(n) once
t0 = time.perf_counter()
hits_set = sum(q in lookup for q in queries)          # O(1) per query -> O(n)
t_set = time.perf_counter() - t0

assert hits_list == hits_set == n // 2
print(f"list: {t_list:.3f} s, set: {t_set:.5f} s, speedup about {t_list / t_set:,.0f}x")
```

The answer is identical; only the growth rate changed.

## Common mistakes

- **Confusing fast with scalable.** A Θ(n²) function can beat a Θ(n log n) one at n = 50 because of constants. Big-O says who wins as n grows, not who wins today.
- **Forgetting hidden loops.** `x in my_list` inside a `for` loop is a nested loop. So is `list.index`, `list.remove`, and string concatenation `s += t` in a loop (it can copy the whole string each time; CPython sometimes avoids the copy, other Pythons do not; use `''.join(parts)`).
- **Ignoring the input that matters.** For a matrix multiply of an (n × k) by a (k × m) matrix the schoolbook cost is Θ(n·k·m). Saying "O(n³)" hides which dimension to shrink.
- **Average versus worst case.** Dict lookups are O(1) on average and O(n) in the rare worst case when many keys collide. Know which one a claim refers to.

## Summary

- Big-O describes how the number of steps grows with input size n, ignoring constants and smaller terms.
- f(n) = O(g(n)) means f(n) ≤ c·g(n) for all large n; Ω is the matching lower bound, Θ means both.
- Doubling n: O(1) and O(log n) barely change, O(n) doubles, O(n²) quadruples, O(2ⁿ) explodes.
- Measure one small run, then use the growth rate to predict large runs.
- In Python, `in` on a list is O(n) and on a set is O(1) on average: the cheapest big speedup you will ever get.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Knuth, D. E. (1976). Big Omicron and big Omega and big Theta. *ACM SIGACT News*, 8(2), 18–24. https://doi.org/10.1145/1008328.1008329
- Cormen, T. H., Leiserson, C. E., Rivest, R. L., Stein, C. (2022). *Introduction to Algorithms*, 4th ed., MIT Press. Chapter 3, "Characterizing Running Times".
- Python Software Foundation. TimeComplexity. https://wiki.python.org/moin/TimeComplexity
