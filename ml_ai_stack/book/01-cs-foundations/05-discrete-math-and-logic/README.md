# 1.5 Discrete math, sets, and logic

> Track: **Core** · Time: ~70 min · Prerequisites: [0.4 Python basics](../../00-start-here/04-python-basics/README.md), [1.1 Complexity and Big-O](../01-complexity-and-big-o/README.md)
>
> You will be able to: use set notation and operations, count arrangements with the product rule, permutations and combinations, check logical equivalences with truth tables, negate quantified statements, and write a proof by induction.

**Origin.** George Boole turned logic into algebra with true/false values in *An Investigation of the Laws of Thought* (1854) ([Boole 1854](#references)). Georg Cantor founded set theory in a series of papers starting in 1874. Augustus De Morgan stated the laws that carry his name in *Formal Logic* (1847).

## Why this matters

This is the language the rest of the book is written in. Probability ([3.1](../../03-probability-and-statistics/01-probability-basics/README.md)) defines events as sets and computes P(A ∪ B) with the same inclusion–exclusion rule you will see here. A learning-theory bound ([7.1](../../07-statistical-learning-theory/01-pac-learning/README.md)) is a statement "there exists a sample size such that, for every hypothesis, ...", and you must be able to read it, and negate it, correctly. Day to day, the same ideas appear in code: a pandas filter is a logical formula, and getting De Morgan wrong drops the wrong rows silently. A hyperparameter grid's size is a product rule. The hashing trick for text features collides by the pigeonhole principle, and the birthday problem tells you how soon.

## Intuition

Three small questions, each a preview of one section:

- **Sets.** 40 users clicked ad A, 25 clicked ad B, 10 clicked both. How many clicked at least one? Adding 40 + 25 counts the 10 twice, so 40 + 25 − 10 = 55.
- **Counting.** A grid search tries 4 learning rates, 3 batch sizes and 5 weight decays. Each run picks one of each, so there are 4 × 3 × 5 = 60 runs. Adding a fourth hyperparameter with 10 values makes it 600.
- **Logic.** You want rows that are *not* (adult *and* employed). That is the same as rows that are *not adult* *or* *not employed*. Writing "not adult and not employed" instead keeps only rows failing both tests, a different and smaller set.

## The idea, precisely

### Sets

A **set** is an unordered collection of distinct elements. x ∈ A means "x is an element of A". A ⊆ B ("A is a subset of B") means every element of A is in B. |A| is the number of elements. ∅ is the empty set. For sets A, B inside a universe U:

| Operation | Notation | Elements | Python |
| --- | --- | --- | --- |
| union | A ∪ B | in A or B (or both) | `a \| b` |
| intersection | A ∩ B | in both | `a & b` |
| difference | A \ B | in A, not in B | `a - b` |
| symmetric difference | A △ B | in exactly one | `a ^ b` |
| complement | Aᶜ | in U, not in A | `u - a` |
| Cartesian product | A × B | ordered pairs (a, b) | `itertools.product(a, b)` |
| power set | 𝒫(A) | all subsets of A | see Build it |

Facts used constantly:

```text
|A ∪ B| = |A| + |B| − |A ∩ B|                  (inclusion–exclusion)
|A × B| = |A| · |B|
|𝒫(A)| = 2^|A|                                (each element is in or out)
(A ∪ B)ᶜ = Aᶜ ∩ Bᶜ,   (A ∩ B)ᶜ = Aᶜ ∪ Bᶜ       (De Morgan's laws)
```

The **Jaccard similarity** of two sets, J(A, B) = |A ∩ B| / |A ∪ B|, is 1 for identical sets and 0 for disjoint ones. It is used to find near-duplicate documents (as sets of words or character n-grams) when cleaning LLM training data.

### Functions

A **function** f: A → B assigns to each element of the *domain* A exactly one element of the *codomain* B. It is

- **injective** (one-to-one) if different inputs give different outputs;
- **surjective** (onto) if every element of B is the output of some input;
- **bijective** if both, so it has an inverse f⁻¹: B → A.

Encoding k categories as the integers 0, ..., k−1 is a bijection, which is why you can decode predictions back to labels. A hash function from strings to 2²⁰ buckets cannot be injective, because there are more strings than buckets. That is the **pigeonhole principle**: if n items go into m boxes and n > m, some box holds at least two.

### Counting

- **Product rule.** A choice made in k independent steps with n₁, n₂, ..., n_k options has n₁·n₂·...·n_k outcomes.
- **Permutations.** Ordered arrangements of k distinct items chosen from n: P(n, k) = n·(n−1)·...·(n−k+1) = n! / (n−k)!. The first slot has n options, the next n − 1, and so on. All n items: n!.
- **Combinations.** Unordered selections of k from n: C(n, k) = n! / (k!·(n−k)!), read "n choose k". Each unordered set of k corresponds to exactly k! orderings, so C(n, k) = P(n, k) / k!.

Worked example: how many 5-card hands from a 52-card deck? Order does not matter, so C(52, 5) = (52·51·50·49·48) / (5·4·3·2·1) = 311,875,200 / 120 = 2,598,960.

**The birthday problem.** Put k items into m equally likely buckets independently. The probability that all land in different buckets is

```text
P(no collision) = (m/m) · ((m−1)/m) · ((m−2)/m) · ... · ((m−k+1)/m)
```

because the i-th item must avoid the i − 1 buckets already used. For m = 365 days this drops below 1/2 at k = 23. In general a collision becomes more likely than not at about k ≈ √(2 m ln 2) ≈ 1.18 √m, far fewer than m. A hash with 2³² values collides with probability about 1/2 after only 77,000 or so items.

### Logic

A **proposition** is a statement that is true (T) or false (F). Connectives:

| p | q | ¬p | p ∧ q (and) | p ∨ q (or) | p → q (implies) | p ↔ q (iff) |
| --- | --- | --- | --- | --- | --- | --- |
| F | F | T | F | F | T | T |
| F | T | T | F | T | T | F |
| T | F | F | F | T | F | F |
| T | T | F | T | T | T | T |

**Implication** p → q is false only when p is true and q is false. "If it rains, the street is wet" is not broken on a dry day. So p → q is equivalent to ¬p ∨ q. Its **contrapositive** ¬q → ¬p is equivalent to it; its **converse** q → p is *not*, and neither is its **inverse** ¬p → ¬q (which is the contrapositive of the converse). The contrapositive is the tool behind many proofs, see "Proof by contradiction" below.

Two formulas are **equivalent** (≡) if they have the same truth value under every assignment. A formula true under every assignment is a **tautology**. With n variables there are 2ⁿ assignments, so a truth table settles any equivalence, slowly but surely. **De Morgan's laws** in logic form: ¬(p ∧ q) ≡ ¬p ∨ ¬q and ¬(p ∨ q) ≡ ¬p ∧ ¬q.

**Quantifiers.** ∀x P(x) ("for all x, P(x)") and ∃x P(x) ("there exists x with P(x)"). Negation swaps them:

```text
¬(∀x P(x))  ≡  ∃x ¬P(x)        "not every model converged" = "some model did not converge"
¬(∃x P(x))  ≡  ∀x ¬P(x)        "no sample is mislabelled" = "every sample is correctly labelled"
```

Python's `all()` and `any()` are ∀ and ∃ over a finite collection, and the same identities hold: `(not all(xs)) == any(not x for x in xs)` (the parentheses matter: `not` binds more loosely than `==`). Note `all([])` is True: a "for all" over nothing is vacuously true.

**Order matters.** Quantifiers of different kinds do not commute. Over the integers, ∀x ∃y (x < y) is true: given x, take y = x + 1. But ∃y ∀x (x < y) is false: it claims one single y larger than every integer, and there is no largest integer. In ∃y ∀x the *same* y must work for every x; in ∀x ∃y the y may depend on x. This is exactly the difference between the definition of a limit (N may depend on ε) and a uniform bound (one N for everything), and it is why learning-theory bounds put "there exists a sample size" before "for every hypothesis".

### Proof by induction

To prove a statement S(n) for every integer n ≥ n₀: prove the **base case** S(n₀); then prove the **inductive step**: if S(k) holds for some k ≥ n₀, then S(k+1) holds. Like dominoes, the first falls and each knocks over the next. It is the proof-side twin of recursion from chapter 1.3.

Claim: 1 + 2 + ... + n = n(n+1)/2 for all n ≥ 1.

- Base, n = 1: the left side is 1, the right side is 1·2/2 = 1.
- Step: assume 1 + ... + k = k(k+1)/2. Then 1 + ... + k + (k+1) = k(k+1)/2 + (k+1) = (k+1)(k/2 + 1) = (k+1)(k+2)/2, which is the formula for n = k+1.

This is the pair count n(n−1)/2 from chapter 1.1, shifted by one.

### Proof by contradiction

To prove S, assume ¬S and derive something false (a contradiction); then ¬S is impossible, so S holds. The pigeonhole principle is proved this way: if every box held at most one item, there would be at most m items, but n > m.

Example: √2 is irrational. Suppose √2 = p/q with whole numbers p and q that have no common factor (a fraction in lowest terms). Squaring gives p² = 2q², so p² is even. Then p is even: if p were odd, p² would be odd (this is the contrapositive of "p² even → p even"). Write p = 2r. Then 4r² = 2q², so q² = 2r² is even and, by the same argument, q is even. Now p and q are both even, contradicting "no common factor". So no such fraction exists.

## Build it

The code is in [`src/discrete_logic.py`](src/discrete_logic.py).

### Step 1: sets and the power set

A neat trick builds the power set: count from 0 to 2ⁿ − 1 in binary, and let bit i of the counter say whether item i is in the subset.

```python
from discrete_logic import power_set, cartesian, jaccard

subsets = power_set(["a", "b", "c"])
print(len(subsets), sorted((sorted(s) for s in subsets), key=lambda s: (len(s), s)))

clicked_a = set(range(0, 40))          # users 0..39
clicked_b = set(range(30, 55))         # users 30..54; users 30..39 clicked both
print(len(clicked_a | clicked_b), len(clicked_a) + len(clicked_b) - len(clicked_a & clicked_b))

print(cartesian([0.1, 0.01], [32, 64]))
doc1 = set("the cat sat on the mat".split())
doc2 = set("the cat sat on a mat".split())
print(f"Jaccard similarity: {jaccard(doc1, doc2):.3f}")
```

Expected output:

```text
8 [[], ['a'], ['b'], ['c'], ['a', 'b'], ['a', 'c'], ['b', 'c'], ['a', 'b', 'c']]
55 55
[(0.1, 32), (0.1, 64), (0.01, 32), (0.01, 64)]
Jaccard similarity: 0.833
```

The two sentences share 5 distinct words (the, cat, sat, on, mat) out of 6 in the union (add "a"), so J = 5/6. We sort before printing because the iteration order of a set of strings changes from run to run.

### Step 2: counting

```python
from discrete_logic import factorial, permutations_count, combinations_count

print("10! =", factorial(10))
print("ordered podiums of 3 from 10 runners:", permutations_count(10, 3))
print("5-card hands:", combinations_count(52, 5))
print("grid search runs:", 4 * 3 * 5)
print("C(n, k) = P(n, k) / k! ?", combinations_count(10, 3) == permutations_count(10, 3) // factorial(3))
```

Expected output:

```text
10! = 3628800
ordered podiums of 3 from 10 runners: 720
5-card hands: 2598960
grid search runs: 60
C(n, k) = P(n, k) / k! ? True
```

### Step 3: the birthday problem and hash collisions

```python
import math
from discrete_logic import birthday_collision

for k in [10, 23, 50, 70]:
    print(f"{k:>3} people: P(shared birthday) = {birthday_collision(k, 365):.3f}")

m = 2**20                           # a hashing-trick feature space with about a million buckets
k = 1
while birthday_collision(k, m) < 0.5:
    k += 1
print(f"m = 2^20 buckets: collision more likely than not from k = {k} items; "
      f"sqrt(2 m ln 2) = {math.sqrt(2 * m * math.log(2)):.0f}")
```

Expected output:

```text
 10 people: P(shared birthday) = 0.117
 23 people: P(shared birthday) = 0.507
 50 people: P(shared birthday) = 0.970
 70 people: P(shared birthday) = 0.999
m = 2^20 buckets: collision more likely than not from k = 1206 items; sqrt(2 m ln 2) = 1206
```

A million buckets, yet 1,206 random items already make a collision more likely than not. Collisions in hashed features are not a rare accident; they are guaranteed in bulk.

### Step 4: truth tables decide equivalences

`truth_table(f)` evaluates a Python function of n booleans on all 2ⁿ inputs.

```python
from discrete_logic import implies, format_truth_table, equivalent, is_tautology

print(format_truth_table(lambda p, q: implies(p, q)))
checks = {
    "De Morgan: not(p and q) == (not p) or (not q)":
        equivalent(lambda p, q: not (p and q), lambda p, q: (not p) or (not q)),
    "implication: (p -> q) == (not p) or q":
        equivalent(lambda p, q: implies(p, q), lambda p, q: (not p) or q),
    "contrapositive: (p -> q) == (not q -> not p)":
        equivalent(lambda p, q: implies(p, q), lambda p, q: implies(not q, not p)),
    "converse: (p -> q) == (q -> p)":
        equivalent(lambda p, q: implies(p, q), lambda p, q: implies(q, p)),
    "tautology: p or not p":
        is_tautology(lambda p: p or not p),
    "distributive: p and (q or r) == (p and q) or (p and r)":
        equivalent(lambda p, q, r: p and (q or r), lambda p, q, r: (p and q) or (p and r)),
}
for name, ok in checks.items():
    print(f"{str(ok):>5}  {name}")
```

Expected output:

```text
p q | out
F F | T
F T | T
T F | F
T T | T
 True  De Morgan: not(p and q) == (not p) or (not q)
 True  implication: (p -> q) == (not p) or q
 True  contrapositive: (p -> q) == (not q -> not p)
False  converse: (p -> q) == (q -> p)
 True  tautology: p or not p
 True  distributive: p and (q or r) == (p and q) or (p and r)
```

The converse fails on the row p = F, q = T. Confusing a statement with its converse is the most common logical error in reading results: "high-performing models use attention" does not mean "models using attention perform well".

### Step 5: check an induction claim numerically

A computer cannot prove "for all n", but it can find a counterexample fast and confirm the base cases:

```python
assert all(sum(range(1, n + 1)) == n * (n + 1) // 2 for n in range(1, 2_000))
assert all(len(power_set(range(n))) == 2**n for n in range(12))
print("formulas hold for every n tested; the induction proof covers the rest")
```

Expected output:

```text
formulas hold for every n tested; the induction proof covers the rest
```

## Use it

The standard library already has everything above. Check our functions against it:

```python
import itertools

assert all(combinations_count(n, k) == math.comb(n, k) for n in range(30) for k in range(n + 2))
assert all(permutations_count(n, k) == math.perm(n, k) for n in range(15) for k in range(n + 1))
assert len(list(itertools.combinations(range(10), 3))) == math.comb(10, 3)
assert len(list(itertools.permutations(range(10), 3))) == math.perm(10, 3)
grid = list(itertools.product([1e-3, 1e-2, 1e-1, 1.0], [32, 64, 128], [0, 1e-5, 1e-4, 1e-3, 1e-2]))
print(len(grid), grid[0])
```

Expected output:

```text
60 (0.001, 32, 0)
```

In NumPy and pandas, logic happens element by element on boolean arrays (*masks*). Use `&`, `|`, `~`, not `and`, `or`, `not`, and parenthesize every comparison, because `&` binds more tightly than `>`:

```python
import numpy as np

age = np.array([15, 22, 37, 41, 68])
employed = np.array([False, True, False, True, True])
adult = age >= 18

mask_wrong = ~adult & ~employed                  # "not adult and not employed"
mask_right = ~(adult & employed)                 # "not (adult and employed)"
mask_demorgan = ~adult | ~employed               # De Morgan's version of the same
print(mask_wrong, mask_right, np.array_equal(mask_right, mask_demorgan))

try:
    age > 18 & age < 65                          # parsed as age > (18 & age) < 65
except ValueError as err:
    print("ValueError:", err)
print(((age > 18) & (age < 65)).tolist())
print("all adults?", adult.all(), " any minors?", (~adult).any(), " all([])?", all([]))
```

Expected output:

```text
[ True False False False False] [ True False  True False False] True
ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()
[False, True, True, True, False]
all adults? False  any minors? True  all([])? True
```

The wrong mask keeps 1 row; the right one keeps 2. Without parentheses Python treats `a > b & c < d` as a chained comparison, `a > (b & c)` and `(b & c) < d`, combined with `and`, which forces an array to a single truth value and fails. In pandas the same mistake is just as common: write `df[(df.age >= 18) & ~df.employed]`.

## Common mistakes

- **Negating "and" as "and".** ¬(p ∧ q) is ¬p ∨ ¬q. In filters, `~(a & b)` is not `~a & ~b`.
- **Reading an implication backwards.** p → q does not give q → p. It does give the contrapositive ¬q → ¬p.
- **Negating quantifiers in place.** The negation of "every model has accuracy above 0.9" is "some model has accuracy at most 0.9", not "every model has accuracy below 0.9".
- **Double counting.** |A ∪ B| is not |A| + |B| when the sets overlap. The same mistake in probability gives P(A or B) > 1.
- **Mixing up ordered and unordered counts.** Choosing a 3-person team from 10 is C(10, 3) = 120; assigning 3 distinct roles is P(10, 3) = 720.

## Summary

- Sets: ∪, ∩, \, complement, × and power set; |A ∪ B| = |A| + |B| − |A ∩ B|, |𝒫(A)| = 2^|A|, and De Morgan's laws swap ∪ and ∩ under complement.
- Counting: product rule, P(n, k) = n!/(n−k)! for ordered, C(n, k) = n!/(k!(n−k)!) for unordered selections.
- Pigeonhole and birthday: hashing into m buckets must collide once there are more than m items, and probably collides after about 1.18√m.
- Logic: p → q ≡ ¬p ∨ q ≡ ¬q → ¬p, but not q → p; truth tables decide any equivalence; ¬∀ = ∃¬ and ¬∃ = ∀¬.
- Induction proves S(n) for all n from a base case and a step S(k) ⇒ S(k+1). In NumPy and pandas use `&`, `|`, `~` with parentheses.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Boole, G. (1854). *An Investigation of the Laws of Thought*. Walton and Maberly, London.
- De Morgan, A. (1847). *Formal Logic: or, The Calculus of Inference, Necessary and Probable*. Taylor and Walton, London.
- Cantor, G. (1874). Ueber eine Eigenschaft des Inbegriffes aller reellen algebraischen Zahlen. *Journal für die reine und angewandte Mathematik*, 77, 258–262.
- Rosen, K. H. (2019). *Discrete Mathematics and Its Applications*, 8th ed. McGraw-Hill. Chapters 1 (logic and proofs), 2 (sets and functions), 5 (induction), 6 (counting).
- Lehman, E., Leighton, F. T., Meyer, A. R. (2017). *Mathematics for Computer Science*. MIT OpenCourseWare. https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/
- Weinberger, K., Dasgupta, A., Langford, J., Smola, A., Attenberg, J. (2009). Feature hashing for large scale multitask learning. *Proceedings of ICML 2009*. https://doi.org/10.1145/1553374.1553516
