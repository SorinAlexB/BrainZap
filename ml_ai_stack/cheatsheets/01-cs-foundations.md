# Cheatsheet: Part 1, CS foundations

Complexity, data structures, algorithms, hardware, floating point, SQL, testing.

## Key ideas and formulas
- **Big-O**: f(n) = O(g(n)) means there are constants c > 0 and n₀ with f(n) ≤ c·g(n) for all n ≥ n₀; Ω is the matching lower bound, Θ means both. Doubling n: O(1) and O(log n) barely change, O(n) doubles, O(n²) quadruples, O(2ⁿ) explodes.
- **Divide and conquer**: T(n) = a·T(n/b) + Θ(n^d), solved by the master theorem. No comparison sort can beat log₂(n!) = Θ(n log n) comparisons in the worst case.
- **Graphs**: BFS, DFS and topological sort (Kahn) are Θ(V + E); Dijkstra is O((V + E) log V) with a min-heap, correct only for non-negative weights.
- **Counting**: P(n, k) = n!/(n−k)! (ordered), C(n, k) = n!/(k!(n−k)!) (unordered); |A ∪ B| = |A| + |B| − |A ∩ B|; |𝒫(A)| = 2^|A|. Hashing into m buckets probably collides after about 1.18√m items.
- **Floating point**: a float is (−1)^s × 1.f × 2^(e − bias). Sign/exponent/stored fraction bits (precision is one more, the hidden bit): float64 = 1/11/52, float32 = 1/8/23, float16 = 1/5/10, bfloat16 = 1/8/7. Machine epsilon 2^−F: about 2.2 × 10⁻¹⁶, 1.2 × 10⁻⁷, 9.8 × 10⁻⁴, 7.8 × 10⁻³; each operation has relative error at most ε/2.
- **Stable log-sum-exp**: log Σ exp(z) = m + log Σ exp(z − m) with m = max z.
- **Dynamic programming**: cost = number of states × work per state; edit distance and LCS are O(mn), knapsack O(nW) (pseudo-polynomial).
- **Float comparison**: |actual − desired| ≤ atol + rtol·|desired|; a correct hand-written gradient agrees with central differences to about 1e-8 in float64.

## When to use what
- Membership tests: a set or dict (O(1) average), not a list (O(n)).
- Ordered lookup or range query: a sorted list with `bisect`, or a balanced search tree. Queue: `deque` (O(1) at both ends). Top-k of n items: a size-k min-heap, O(n log k) time, O(k) memory, or `np.partition`.
- Sorting: `sorted` (stable Timsort); `np.sort(kind="stable")` when ties matter. Merge sort is Θ(n log n) always and stable; quicksort is Θ(n log n) expected, Θ(n²) worst case.
- Fewest-edge paths: BFS. Weighted non-negative paths: Dijkstra. Dependency order or cycle detection: topological order.
- I/O-bound Python: threads. CPU-bound pure Python: processes (CPython's GIL). Amdahl's law caps speedup at 1/(1 − p).
- Big numeric graphs: `scipy.sparse.csgraph`; convenience: NetworkX.
- Subproblems recur and optimal solutions use optimal subsolutions: DP (`functools.cache` top-down; bottom-up for deep recursions).

## Pitfalls
- A recursive function needs a base case; CPython stops at about 1,000 levels of recursion.
- Catastrophic cancellation: subtracting nearly equal numbers exposes earlier rounding errors; fix with algebra (2 sin²(x/2), two-pass variance, `log1p`). float16 overflows above 65,504 and underflows below about 6 × 10⁻⁸ (values under about 3 × 10⁻⁸ become zero); use bfloat16 or loss scaling.
- Memory is a hierarchy (registers, L1/L2/L3, DRAM, SSD, disk, network); contiguous sequential access is fast, strided or random wastes cache lines.
- SQL: logical order is FROM/JOIN → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT; without ORDER BY row order is undefined. NULL is unknown; NOT IN with a NULL returns nothing; one-to-many joins repeat rows, and two of them multiply. Use parameters against SQL injection and cutoff dates against feature leakage.
- p → q is equivalent to ¬q → ¬p, but not to q → p. In NumPy and pandas use `&`, `|`, `~` with parentheses.
- `assert_allclose(x, 0.0)` needs an explicit `atol`: the default atol is 0.
- A WHERE on the right table of a LEFT JOIN turns it into an inner join; put the condition in ON.
- ML bugs usually produce plausible numbers, not crashes: write tests against a closed form, a trusted library, or a property.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [1.1](../book/01-cs-foundations/01-complexity-and-big-o/README.md) | Complexity and Big-O | Core |
| [1.2](../book/01-cs-foundations/02-data-structures/README.md) | Core data structures | Core |
| [1.3](../book/01-cs-foundations/03-recursion-and-sorting/README.md) | Recursion, divide and conquer, sorting | Core |
| [1.4](../book/01-cs-foundations/04-graphs-and-search/README.md) | Graphs, BFS, DFS, and shortest paths | Core |
| [1.5](../book/01-cs-foundations/05-discrete-math-and-logic/README.md) | Discrete math, sets, and logic | Core |
| [1.6](../book/01-cs-foundations/06-how-computers-work/README.md) | How computers work: CPU, memory, GPU, parallelism | Core |
| [1.7](../book/01-cs-foundations/07-floating-point/README.md) | Floating point and numerical precision | Core |
| [1.8](../book/01-cs-foundations/08-sql-and-databases/README.md) | SQL and relational databases | Core |
| [1.9](../book/01-cs-foundations/09-dynamic-programming/README.md) | Dynamic programming | Deep |
| [1.10](../book/01-cs-foundations/10-software-engineering-for-ml/README.md) | Software engineering for ML: tests, types, debugging | Core |

[Part README](../book/01-cs-foundations/README.md). Core = Fast track; Deep = Full track only.

