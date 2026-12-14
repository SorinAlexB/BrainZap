# 1.3 Recursion, divide and conquer, sorting

> Track: **Core** · Time: ~75 min · Prerequisites: [1.1 Complexity and Big-O](../01-complexity-and-big-o/README.md), [1.2 Core data structures](../02-data-structures/README.md)
>
> You will be able to: write a recursive function with a correct base case, solve the recurrences of divide-and-conquer algorithms, implement merge sort and quicksort, and explain why no comparison sort beats n log n.

**Origin.** John von Neumann described merge sort in 1945 ([Knuth 1998, §5.5](#references)). Tony Hoare invented quicksort around 1960 and published it in full in 1962 ([Hoare 1962](#references)). Python's built-in sort is Timsort, written by Tim Peters in 2002 and first released in Python 2.3.

## Why this matters

Sorting shows up everywhere in ML, usually hidden inside a library call: computing a median or a quantile, ranking predictions to draw a ROC curve, finding the top-k tokens to sample from in an LLM, building a decision tree by sorting each feature to find the best split. Knowing that sorting costs O(n log n), while finding a median or a top-k can be done in O(n), tells you when a call is wasteful. Recursion, the other half of this chapter, is how tree models, tree-structured data (JSON, parse trees), and divide-and-conquer algorithms are naturally written, and you need to know its one practical limit: Python stops at about 1,000 nested calls.

## Intuition

**Recursion** solves a problem by solving a smaller copy of the same problem. To count the people in a queue, ask the person behind you how many people are behind them and add one. The last person, with no one behind, answers 0. That last person is the **base case**; without it the questions never stop.

**Divide and conquer** splits a problem into several smaller copies, solves each recursively, and combines the answers. Sorting a deck of cards:

1. Split the deck in two halves.
2. Sort each half (recursively, by the same method).
3. Merge: look at the top card of each sorted half, take the smaller, repeat.

Merging two sorted piles of total size n takes at most n − 1 comparisons. The halving can happen only about log₂ n times before piles have one card. Each "level" of halving does about n comparisons of merging in total, so the whole sort costs about n log₂ n comparisons.

```mermaid
graph TD
    A["[5, 2, 8, 1]"] --> B["[5, 2]"]
    A --> C["[8, 1]"]
    B --> D["[5]"]
    B --> E["[2]"]
    C --> F["[8]"]
    C --> G["[1]"]
    D --> H["merge: [2, 5]"]
    E --> H
    F --> I["merge: [1, 8]"]
    G --> I
    H --> J["merge: [1, 2, 5, 8]"]
    I --> J
```

## The idea, precisely

### Recursion and the call stack

A recursive function has a **base case** that returns without recursing and a **recursive case** that calls itself on a strictly smaller input. "Strictly smaller" is what guarantees it stops. Each active call keeps its own local variables in a *stack frame*; frames pile up on the **call stack** until the base case is reached, then unwind. Recursion of depth d therefore uses O(d) memory even if each call does O(1) work. CPython limits the depth (default `sys.getrecursionlimit()` = 1000) and raises `RecursionError` beyond it, to protect the interpreter from overflowing the real C stack.

### Recurrences

Let T(n) be the cost on input size n. Merge sort does two half-size sorts plus a linear merge:

```text
T(n) = 2 T(n/2) + c·n,     T(1) = c
```

Unroll it. Level 0 does cn work. Level 1 has 2 subproblems of size n/2: 2 · c(n/2) = cn. Level k has 2^k subproblems of size n/2^k: again cn. There are log₂ n levels before size 1, so T(n) = c·n·log₂ n + c·n = Θ(n log n).

The general pattern T(n) = a·T(n/b) + Θ(n^d), with a ≥ 1 subproblems of size n/b, b > 1, d ≥ 0, is solved by the **master theorem** ([Cormen et al. 2022, §4.5](#references)):

```text
if d > log_b(a):   T(n) = Θ(n^d)              the top-level work dominates
if d = log_b(a):   T(n) = Θ(n^d · log n)       every level costs the same
if d < log_b(a):   T(n) = Θ(n^(log_b a))       the leaves dominate
```

Merge sort: a = 2, b = 2, d = 1, log₂ 2 = 1, the middle case: Θ(n log n). Binary search: a = 1, b = 2, d = 0, log₂ 1 = 0, middle case: Θ(log n).

### Sorting algorithms

- **Insertion sort.** Grow a sorted prefix; insert each new item by shifting larger ones right. Worst case (reversed input) n(n−1)/2 comparisons, Θ(n²). Best case (already sorted) n − 1 comparisons. Excellent on tiny or nearly sorted inputs, which is why real libraries use it for short runs.
- **Merge sort.** Θ(n log n) in every case. Needs O(n) extra memory for merging. **Stable**: equal items keep their original order, as long as the merge takes from the left half on ties.
- **Quicksort.** Pick a *pivot*, partition the items into those less than, equal to, and greater than it, then sort the outer parts recursively. If the pivot always lands near the middle, T(n) = 2T(n/2) + Θ(n) = Θ(n log n). If it is always the smallest item (first-item pivot on sorted input), T(n) = T(n−1) + Θ(n) = Θ(n²). A **random** pivot makes the expected number of comparisons 2(n+1)H_n − 4n ≈ 2n ln n ≈ 1.39 n log₂ n on *every* input, where H_n = 1 + 1/2 + ... + 1/n ([Sedgewick and Wayne 2011, §2.3](#references)). In-place partitioning needs no extra array, which is why quicksort variants are fast in practice (our version builds new lists for clarity; library versions partition in place, for example with Lomuto or Hoare partitioning). For quicksort we count one comparison per item per partition, the textbook convention behind 2(n+1)H_n − 4n; our three-way split actually performs up to two.

### The n log n lower bound

Any algorithm that sorts by comparing pairs of items needs at least ⌈log₂(n!)⌉ comparisons in the worst case. The argument: the n items can arrive in n! orders, and the algorithm must do something different for each (otherwise it would output two different orderings the same way, and one would be wrong). Each comparison has two outcomes, so k comparisons can distinguish at most 2^k cases. We need 2^k ≥ n!, so k ≥ log₂(n!). By Stirling's approximation, log₂(n!) = n log₂ n − n log₂ e + O(log n), which is Θ(n log n). Merge sort is therefore optimal up to a constant. Algorithms that do not compare, such as counting sort on small integers, are not bound by this.

## Build it

The code is in [`src/sorting_scratch.py`](src/sorting_scratch.py). Each sort returns `(sorted_list, comparisons)`.

### Step 1: recursion and its limit

```python
import sys
from sorting_scratch import factorial, depth, binary_search_rec

print(factorial(5), factorial(20))
print("recursion limit:", sys.getrecursionlimit())
print("depth 900 works:", depth(900))
try:
    depth(5_000)
except RecursionError as err:
    print("depth 5000:", type(err).__name__)

data = [2, 3, 5, 7, 11, 13, 17]
print(binary_search_rec(data, 11), binary_search_rec(data, 4))
```

Expected output:

```text
120 2432902008176640000
recursion limit: 1000
depth 900 works: 900
depth 5000: RecursionError
4 -1
```

Python integers have no fixed size, so 20! = 2,432,902,008,176,640,000 is exact. The limit applies to depth, not to the total number of calls: merge sort on a million items makes about two million calls but is only about 20 deep.

### Step 2: merge sort

The heart of merge sort is `merge`. On ties it takes from the left list, which makes the sort stable.

```python
from sorting_scratch import merge, merge_sort

print(merge([1, 4, 9], [2, 3, 10]))
print(merge_sort([5, 2, 8, 1, 9, 3]))
```

Expected output:

```text
([1, 2, 3, 4, 9, 10], 5)
([1, 2, 3, 5, 8, 9], 10)
```

Merging 3 + 3 items took 5 comparisons: n − 1 for n = 6, the maximum, because neither list ran out early.

### Step 3: count comparisons and compare with the theory

```python
import math
import random
from sorting_scratch import insertion_sort, quicksort

rng = random.Random(0)
print(f"{'n':>6} {'insertion':>10} {'merge':>8} {'quick':>8} {'log2(n!)':>9} {'n log2 n':>9}")
for n in [10, 100, 1_000, 10_000]:
    data = [rng.random() for _ in range(n)]
    ins = insertion_sort(data)[1] if n <= 1_000 else None
    mrg = merge_sort(data)[1]
    qck = quicksort(data, random.Random(1))[1]
    lower = math.lgamma(n + 1) / math.log(2)          # log2(n!) without computing n!
    ins_s = f"{ins:>10}" if ins is not None else f"{'(slow)':>10}"
    print(f"{n:>6} {ins_s} {mrg:>8} {qck:>8} {lower:>9.0f} {n * math.log2(n):>9.0f}")
```

Expected output:

```text
     n  insertion    merge    quick  log2(n!)  n log2 n
    10         32       23       26        22        33
   100       2612      543      646       525       664
  1000     243341     8732    10930      8529      9966
 10000     (slow)   120470   163443    118458    132877
```

Three things to read off the table:

- Insertion sort on random data does about n²/4 comparisons (243,341 ≈ 1000²/4); going from 100 to 1,000 multiplied the work by 93, close to 100.
- Merge sort sits just above the lower bound log₂(n!) at every size. No comparison sort can do much better.
- Random-pivot quicksort does from about 13% more comparisons than merge sort at n = 10 to 36% more at n = 10,000; the ratio grows towards 1.39. It is close to the predicted 2(n+1)H_n − 4n ≈ 10,986 for n = 1,000. In compiled code it is still usually faster, because partitioning in place moves less memory.

### Step 4: the worst case of quicksort

With the first item as pivot, already-sorted input is the worst case: every partition peels off one item.

```python
sorted_input = list(range(500))
print("first-item pivot :", quicksort(sorted_input)[1], " = n(n-1)/2 =", 500 * 499 // 2)
print("random pivot     :", quicksort(sorted_input, random.Random(1))[1])
print("insertion sort   :", insertion_sort(sorted_input)[1], " (best case: n - 1)")
print("merge sort       :", merge_sort(sorted_input)[1])
```

Expected output:

```text
first-item pivot : 124750  = n(n-1)/2 = 124750
random pivot     : 4982
insertion sort   : 499  (best case: n - 1)
merge sort       : 2216
```

The first-item pivot is also 500 calls deep. On `list(range(1000))` it would exceed the recursion limit, a real failure mode of naive recursive code. Random pivots make that astronomically unlikely, whatever the input.

## Use it

In practice you call `sorted(...)`, `list.sort()`, or `numpy.sort`. Check our sorts against them, including stability:

```python
import numpy as np

rng = random.Random(2)
data = [rng.randint(0, 50) for _ in range(2_000)]
assert merge_sort(data)[0] == quicksort(data, rng)[0] == sorted(data)
assert np.array_equal(np.sort(np.array(data)), np.array(sorted(data)))

# Stability: sort (name, score) records by score only; ties must keep input order.
class ByScore:
    """Wraps a record so that comparisons look at the score only."""
    def __init__(self, rec):
        self.rec = rec

    def __le__(self, other):
        return self.rec[1] <= other.rec[1]


records = [("ana", 3), ("bo", 1), ("cy", 3), ("di", 2), ("ed", 1)]
ours = [w.rec for w in merge_sort([ByScore(r) for r in records])[0]]
print(ours)
print(sorted(records, key=lambda r: r[1]))
```

Expected output:

```text
[('bo', 1), ('ed', 1), ('di', 2), ('ana', 3), ('cy', 3)]
[('bo', 1), ('ed', 1), ('di', 2), ('ana', 3), ('cy', 3)]
```

The guarantees of the tools you will use:

| Call | Algorithm | Worst case | Stable |
| --- | --- | --- | --- |
| `sorted(x)`, `list.sort()` | Timsort: merge sort plus insertion sort, exploits already-sorted runs | O(n log n) | yes, guaranteed |
| `np.sort(x)` (default `kind="quicksort"`) | an introsort-style quicksort | O(n log n) | no |
| `np.sort(x, kind="stable")` | radix sort or Timsort, depending on the dtype | O(n log n) | yes |
| `np.argsort(x)` | the indices that would sort x | as above | as above |
| `np.partition(x, k)`, `np.argpartition` | introselect: k-th item in place, smaller ones before it | O(n) | no |
| `pandas.DataFrame.sort_values` | NumPy sort under the hood | O(n log n) | single column: only with `kind="stable"` (the default quicksort is not); several columns: always stable |

Stability lets you sort by several keys: sort by the secondary key first, then stably by the primary key. And when you only need the k-th smallest item (a median) or the top-k, `np.partition` avoids the full sort:

```python
x = np.array([0.3, 0.9, 0.1, 0.7, 0.5, 0.2, 0.8])
k = 3
top3 = x[np.argpartition(x, -k)[-k:]]          # the 3 largest, in no particular order
print(np.sort(top3), np.median(x), np.partition(x, len(x) // 2)[len(x) // 2])
```

Expected output:

```text
[0.7 0.8 0.9] 0.5 0.5
```

## Common mistakes

- **A missing or unreachable base case.** `def f(n): return n * f(n - 1)` never stops (and with a float n the check `n == 0` may never be true). Make the base case cover every smallest input, and make each call strictly smaller.
- **Deep recursion on big inputs in Python.** A recursive linked-list walk, or a recursive DFS down a path longer than about 1,000 nodes (for example a 10,000-node chain), raises `RecursionError`. Rewrite it with an explicit stack (a list) or a loop. Raising the limit with `sys.setrecursionlimit` can crash the interpreter if the C stack runs out.
- **Assuming NumPy's default sort is stable.** If ties carry meaning (ranks, multi-key sorts), pass `kind="stable"`.
- **Sorting to get a median or a top-k.** That is O(n log n) where O(n) suffices: use `np.partition`, `np.argpartition`, or `heapq.nlargest` for small k.
- **Comparing floats with NaN.** NaN is not less than, greater than, or equal to anything, so a comparison sort can silently produce garbage order on a list with NaNs. NumPy puts NaNs at the end; Python's `sorted` does not handle them. Remove or fill NaNs first.

## Summary

- A recursive function needs a base case and calls on strictly smaller inputs; its depth costs stack memory, and CPython stops at about 1,000 levels.
- Divide and conquer: T(n) = a·T(n/b) + Θ(n^d) is solved by the master theorem; merge sort is the balanced case, Θ(n log n).
- Merge sort is Θ(n log n) always and stable; quicksort is Θ(n log n) expected with a random pivot and Θ(n²) worst case; insertion sort is Θ(n²) but fast on tiny or nearly sorted input.
- No comparison sort can beat log₂(n!) = Θ(n log n) comparisons in the worst case.
- Use `sorted` (stable Timsort), `np.sort(kind="stable")` when ties matter, and `np.partition` when you only need the k-th item or a top-k.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hoare, C. A. R. (1962). Quicksort. *The Computer Journal*, 5(1), 10–16. https://doi.org/10.1093/comjnl/5.1.10
- Knuth, D. E. (1998). *The Art of Computer Programming, Vol. 3: Sorting and Searching*, 2nd ed. Addison-Wesley. §5.5 (summary, history and bibliography, including von Neumann's 1945 merge sort), §5.2 (internal sorting), §5.3.1 (the comparison lower bound).
- Cormen, T. H., Leiserson, C. E., Rivest, R. L., Stein, C. (2022). *Introduction to Algorithms*, 4th ed. MIT Press. Chapters 2 (merge sort), 4 (recurrences and the master theorem), 7 (quicksort), 8 (lower bounds for sorting), 9 (selection in linear time).
- Sedgewick, R., Wayne, K. (2011). *Algorithms*, 4th ed. Addison-Wesley. §2.3 (quicksort analysis).
- Peters, T. (2002). listsort.txt: description of Timsort in the CPython source. https://github.com/python/cpython/blob/main/Objects/listsort.txt
- NumPy documentation. `numpy.sort`. https://numpy.org/doc/stable/reference/generated/numpy.sort.html
