# 1.9 Dynamic programming

> Track: **Deep** · Time: ~80 min · Prerequisites: [1.3 Recursion, divide and conquer, sorting](../03-recursion-and-sorting/README.md), [1.2 Core data structures](../02-data-structures/README.md)
>
> You will be able to: recognize overlapping subproblems and optimal substructure, write a recurrence, turn it into top-down (memoized) or bottom-up (tabulated) code, recover the optimal solution from the table, and solve coin change, longest common subsequence, edit distance and knapsack.

**Origin.** Richard Bellman developed dynamic programming at the RAND Corporation in the early 1950s and set it out in the book *Dynamic Programming* (1957) ([Bellman 1957](#references)). "Programming" meant planning, as in "linear programming", not writing code. The edit distance is due to Vladimir Levenshtein (1965; English translation 1966), and the table algorithm for it to Wagner and Fischer (1974), among others who found it independently ([Wagner and Fischer 1974](#references)).

## Why this matters

Dynamic programming (DP) is how an exponential search becomes a polynomial one, and it shows up all over ML under other names. The Viterbi algorithm that decodes the most likely state sequence of a hidden Markov model ([7.6](../../07-statistical-learning-theory/06-hidden-markov-models/README.md)) is DP over time steps. The forward algorithm, CTC loss in speech recognition and dynamic time warping for time series are DP tables. Value iteration in reinforcement learning is DP on the Bellman equation. Word error rate (WER), the standard metric for speech recognition, and character error rate for OCR are edit distances. Once you can see "the answer for a big input is built from answers for smaller inputs that overlap", you can read all of these as one idea.

## Intuition

Compute F(5) from the definition F(n) = F(n−1) + F(n−2), F(0) = 0, F(1) = 1:

```mermaid
graph TD
    A["F(5)"] --> B["F(4)"]
    A --> C["F(3)"]
    B --> D["F(3)"]
    B --> E["F(2)"]
    C --> F["F(2)"]
    C --> G["F(1)"]
    D --> H["F(2)"]
    D --> I["F(1)"]
    E --> J["F(1)"]
    E --> K["F(0)"]
    F --> L["F(1)"]
    F --> M["F(0)"]
```

(The F(2) leaves would expand further; they are cut off to keep the picture small.) F(3) is computed twice and F(2) three times. The tree has about φⁿ nodes, where φ ≈ 1.618 is the golden ratio, but there are only n + 1 *different* subproblems. Remember each answer the first time you compute it and the exponential tree collapses to a line. That is the whole trick: **solve each distinct subproblem once**.

## The idea, precisely

DP applies when a problem has two properties:

1. **Optimal substructure.** An optimal solution is built from optimal solutions of subproblems. The shortest path from A to C through B consists of a shortest path from A to B and one from B to C.
2. **Overlapping subproblems.** The same subproblems recur many times in a naive recursion. (Merge sort's subproblems do not overlap, which is why it is divide and conquer, not DP.)

The recipe:

1. **Define the state**: what a subproblem is, e.g. "D[i][j] = edit distance between the first i characters of a and the first j of b".
2. **Write the recurrence**: the answer for a state from smaller states, plus base cases.
3. **Choose an order**: either *top-down* (recursion plus a cache, called **memoization**: only the states actually reached are computed) or *bottom-up* (**tabulation**: fill a table in an order where every state's dependencies come first; no recursion limit, and when each row needs only the previous one you can keep just two rows, as in the edit-distance code below).
4. **Recover the solution**, if you need more than its value, by walking back through the table and checking which choice achieved each optimum.

Cost = (number of states) × (work per state).

### Four classic recurrences

**Coin change (fewest coins).** Coins of values c₁, ..., c_k, unlimited supply. best(0) = 0 and

```text
best(a) = 1 + min { best(a − c) : c ≤ a }                 states: amount + 1, work: k each
```

Greedy (always take the largest coin that fits) is optimal for US coins but not in general: with coins {1, 3, 4} and amount 6, greedy takes 4 + 1 + 1 (3 coins), DP finds 3 + 3 (2 coins).

**Longest common subsequence (LCS).** A *subsequence* keeps some elements in order, not necessarily adjacent. For sequences x (length m) and y (length n), let L[i][j] be the LCS length of the prefixes x[:i] and y[:j]. L[0][j] = L[i][0] = 0 and

```text
L[i][j] = L[i−1][j−1] + 1                   if x[i−1] = y[j−1]
        = max(L[i−1][j], L[i][j−1])          otherwise
```

Reason: if the last elements match, some LCS uses them both; if not, at least one of the two last elements is not in the LCS, so drop it. Θ(mn) time and memory.

**Edit distance (Levenshtein).** The fewest single-element insertions, deletions and substitutions that turn a into b. With D[i][0] = i and D[0][j] = j,

```text
D[i][j] = min( D[i−1][j] + 1,                      delete a[i−1]
               D[i][j−1] + 1,                      insert b[j−1]
               D[i−1][j−1] + [a[i−1] ≠ b[j−1]] )   substitute (cost 0 if equal)
```

Each row depends only on the previous row, so the distance itself needs only Θ(n) memory; recovering the alignment needs the full table (or a cleverer method such as Hirschberg's).

**0/1 knapsack.** Items with integer weights wᵢ and values vᵢ, capacity W; take each item at most once. With V[0][w] = 0,

```text
V[i][w] = max( V[i−1][w],                 skip item i
               V[i−1][w − wᵢ] + vᵢ )      take it (only if wᵢ ≤ w)
```

Θ(n·W) time. That is **pseudo-polynomial**: polynomial in the *value* of W, but exponential in the number of bits needed to write W down. Knapsack is NP-hard in general; DP is fast when W is small.

## Build it

The code is in [`src/dynprog.py`](src/dynprog.py).

### Step 1: three ways to compute Fibonacci

```python
from dynprog import fib_naive, fib_memo, fib_table

for n in [10, 20, 25]:
    calls = [0]
    value = fib_naive(n, calls)
    print(f"F({n}) = {value:>6}   naive calls: {calls[0]:>7,}   = 2*F({n + 1}) - 1: {2 * fib_table(n + 1) - 1:>7,}")
print("F(90) memoized:", fib_memo(90), "  bottom-up:", fib_table(90))
```

Expected output:

```text
F(10) =     55   naive calls:     177   = 2*F(11) - 1:     177
F(20) =   6765   naive calls:  21,891   = 2*F(21) - 1:  21,891
F(25) =  75025   naive calls: 242,785   = 2*F(26) - 1: 242,785
F(90) memoized: 2880067194370816120   bottom-up: 2880067194370816120
```

The number of naive calls C(n) satisfies C(n) = 1 + C(n−1) + C(n−2) with C(0) = C(1) = 1, whose solution is 2F(n+1) − 1: exponential. F(90) naively would take about 9 × 10¹⁸ calls; with DP it takes about 90 additions.

### Step 2: coin change

```python
from dynprog import min_coins, count_change

print("63 cents, US coins:", min_coins([1, 5, 10, 25], 63))
print("6 with {1, 3, 4}  :", min_coins([1, 3, 4], 6), "(greedy would use 3)")
print("3 with {5, 10}    :", min_coins([5, 10], 3))
print("ways to make 1 dollar from 1, 5, 10, 25, 50 cents:", count_change([1, 5, 10, 25, 50], 100))
```

Expected output:

```text
63 cents, US coins: 6
6 with {1, 3, 4}  : 2 (greedy would use 3)
3 with {5, 10}    : None
ways to make 1 dollar from 1, 5, 10, 25, 50 cents: 292
```

63 = 25 + 25 + 10 + 1 + 1 + 1. `count_change` is a different DP on the same states: ways[a] counts combinations instead of minimizing. Its outer loop over coins makes it count {1, 2} and {2, 1} once; swapping the loops would count ordered sequences instead.

### Step 3: longest common subsequence, with the table

```python
from dynprog import lcs, lcs_table

x, y = "AGGTAB", "GXTXAYB"
L = lcs_table(x, y)
print("     " + "  ".join(" " + y))
for i, row in enumerate(L):
    print((" " + x)[i], " ", "  ".join(str(v) for v in row))
```

Expected output:

```text
        G  X  T  X  A  Y  B
    0  0  0  0  0  0  0  0
A   0  0  0  0  0  1  1  1
G   0  1  1  1  1  1  1  1
G   0  1  1  1  1  1  1  1
T   0  1  1  2  2  2  2  2
A   0  1  1  2  2  3  3  3
B   0  1  1  2  2  3  3  4
```

The table fills row by row; each cell looks only up, left and diagonally up-left. The bottom-right cell is the answer, and walking back from it (diagonal on a match, otherwise toward the larger neighbour) spells out the subsequence:

```python
print("LCS:", "".join(lcs(x, y)), " length", L[-1][-1])
```

Expected output:

```text
LCS: GTAB  length 4
```

`diff` tools and version control compute line-by-line LCS variants to show what changed between two files.

### Step 4: edit distance and word error rate

```python
from dynprog import edit_distance, edit_script

print(edit_distance("kitten", "sitting"), edit_script("kitten", "sitting"))

reference = "the cat sat on the mat".split()
hypothesis = "the cat sit on mat".split()
wer = edit_distance(reference, hypothesis) / len(reference)
print(f"WER = {edit_distance(reference, hypothesis)} / {len(reference)} = {wer:.3f}")
print(edit_script(reference, hypothesis))
```

Expected output:

```text
3 ['sub k->s', 'keep i', 'keep t', 'keep t', 'sub e->i', 'keep n', 'ins g']
WER = 2 / 6 = 0.333
['keep the', 'keep cat', 'sub sat->sit', 'keep on', 'del the', 'keep mat']
```

The same function works on characters and on words, because it only compares elements for equality. WER is the word-level edit distance divided by the number of reference words; it can exceed 1 when the hypothesis has many extra words.

### Step 5: knapsack

```python
from dynprog import knapsack

weights = [1, 3, 4, 5]
values = [1, 4, 5, 7]
best, chosen = knapsack(weights, values, capacity=7)
print("best value:", best, " items:", chosen, " weight used:", sum(weights[i] for i in chosen))
```

Expected output:

```text
best value: 9.0  items: [1, 2]  weight used: 7
```

Greedy by value per weight would pick item 3 (7/5 = 1.4) first, then only item 0 fits: value 8. DP finds items 1 and 2 for 9.

## Use it

Python's `functools.cache` (an unbounded `lru_cache`) turns a recursive function into a memoized one with a decorator: the top-down DP from Step 1 with no hand-written dictionary.

```python
from functools import cache


def edit_distance_memo(a, b):
    """Top-down version of the edit-distance recurrence, cached on indices."""
    @cache
    def go(i, j):                 # distance between a[:i] and b[:j]
        if i == 0 or j == 0:
            return i + j
        return min(go(i - 1, j) + 1,
                   go(i, j - 1) + 1,
                   go(i - 1, j - 1) + (a[i - 1] != b[j - 1]))

    return go(len(a), len(b)), go.cache_info().currsize     # distance, states reached


pairs = [("kitten", "sitting"), ("flaw", "lawn"), ("intention", "execution"), ("", "abc")]
results = [edit_distance_memo(a, b) for a, b in pairs]
for (a, b), (d, _) in zip(pairs, results):
    assert d == edit_distance(a, b)
print([d for d, _ in results], [n for _, n in results], "cached states")
```

Expected output:

```text
[3, 2, 5, 3] [56, 25, 100, 1] cached states
```

The cache holds one entry per state (i, j) reached, the cells of the bottom-up table: (6 + 1)(7 + 1) = 56 for kitten and sitting, and a single state for the empty string. Cache on small hashable state such as indices, not on slices of the input: slicing copies up to n characters per call and makes every cache key a copy of a prefix, which would turn the O(mn) cost into O(mn(m + n)). Top-down DP is the quickest to write; bottom-up is safer for long inputs because the recursion depth is about len(a) + len(b) and Python stops at about 1,000 (chapter 1.3).

For knapsack-type problems at real scale you would use an integer-programming solver rather than a hand-written table. SciPy ships one; it agrees with our DP:

```python
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

w, v = np.array(weights), np.array(values)
res = milp(c=-v,                                        # milp minimizes, so negate the values
           constraints=LinearConstraint(w[None, :], -np.inf, 7),
           integrality=np.ones(len(w)), bounds=Bounds(0, 1))
print("milp:", -res.fun, np.flatnonzero(res.x.round()).tolist())
```

Expected output:

```text
milp: 9.0 [1, 2]
```

Where DP lives in the libraries you will use:

| Problem | DP inside |
| --- | --- |
| HMM decoding and likelihood | Viterbi and forward algorithms (`hmmlearn`, chapter 7.6) |
| speech recognition training | CTC loss (`torch.nn.CTCLoss`) |
| comparing time series of different speeds | dynamic time warping |
| ASR and OCR evaluation | WER and CER (edit distance) |
| reinforcement learning with a known model | value iteration and policy iteration on the Bellman equation |
| text diff, sequence alignment | LCS, Needleman–Wunsch, Smith–Waterman |

## Common mistakes

- **Wrong state.** If the recurrence needs information the state does not hold, the DP is wrong, not just slow. For knapsack the state must include the remaining capacity, not only the item index.
- **Wrong fill order.** Bottom-up code must compute a state's dependencies before the state. In 0/1 knapsack with a single 1-D array, iterate capacity *downwards*; iterating upwards lets an item be used twice (which is the unbounded knapsack).
- **Off-by-one between prefix lengths and indices.** D[i][j] refers to prefixes of length i and j, so the characters compared are a[i−1] and b[j−1]. Reserve row 0 and column 0 for the empty prefix.
- **Memoizing on mutable arguments.** `functools.cache` needs hashable arguments; pass tuples or strings, not lists. A dict cache keyed on `id(obj)` gives wrong answers when objects are reused.
- **Assuming greedy is optimal.** Coin change with {1, 3, 4} and knapsack by value density both fail greedily. Prove the greedy choice property or use DP.

## Summary

- DP works when optimal solutions are built from optimal subsolutions and the same subproblems recur; solve each distinct subproblem once.
- Recipe: state, recurrence with base cases, evaluation order (top-down memoization or bottom-up table), then backtrack to recover the solution.
- Cost = number of states × work per state: Fibonacci O(n), coin change O(amount·k), LCS and edit distance O(mn), knapsack O(nW) (pseudo-polynomial).
- Edit distance on words gives WER; LCS powers diff; Viterbi, CTC, DTW and value iteration are DP tables.
- `functools.cache` gives top-down DP in one line; prefer bottom-up for deep recursions.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8), 707–710 (Russian original 1965).
- Wagner, R. A., Fischer, M. J. (1974). The string-to-string correction problem. *Journal of the ACM*, 21(1), 168–173. https://doi.org/10.1145/321796.321811
- Cormen, T. H., Leiserson, C. E., Rivest, R. L., Stein, C. (2022). *Introduction to Algorithms*, 4th ed. MIT Press. Chapter 14 (dynamic programming, including LCS).
- Kleinberg, J., Tardos, É. (2006). *Algorithm Design*. Addison-Wesley. Chapter 6 (dynamic programming, including knapsack and sequence alignment).
- Python Software Foundation. `functools.cache`. https://docs.python.org/3/library/functools.html#functools.cache
