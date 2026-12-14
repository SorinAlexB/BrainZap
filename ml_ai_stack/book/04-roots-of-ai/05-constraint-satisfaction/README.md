# 4.5 Constraint satisfaction

> Track: **Deep** · Time: ~80 min · Prerequisites: [4.1 Intelligent agents and uninformed search](../01-agents-and-uninformed-search/README.md), [1.4 Graphs, BFS, DFS, and shortest paths](../../01-cs-foundations/04-graphs-and-search/README.md)
>
> You will be able to: write map colouring, Sudoku and n-queens as constraint satisfaction problems, solve them with backtracking search, speed it up with the MRV and least-constraining-value heuristics, forward checking and AC-3, solve large instances with min-conflicts local search, and check your answers against an integer-programming solver.

**Origin.** Backtracking as a general programming technique was described by Solomon Golomb and Leonard Baumert in 1965 ([Golomb & Baumert 1965](#references)). Constraint propagation became a method of its own with David Waltz's program for labelling the lines of drawings of 3-D scenes ([Waltz 1975](#references)), and Alan Mackworth gave the arc-consistency algorithm AC-3 ([Mackworth 1977](#references)). Robert Haralick and Gordon Elliott introduced forward checking and the "fail-first" variable ordering ([Haralick & Elliott 1980](#references)).

## Why this matters

In [4.1](../01-agents-and-uninformed-search/README.md) a state was a black box: search could only ask "is this a goal?". Many real problems are not like that. A timetable, a shift roster, a chip layout or a Sudoku is a set of choices that must agree with each other, and the *reason* a partial answer fails is visible: these two exams share a student and sit in the same slot. A solver that reads the constraints can rule out whole regions of the search space before it visits them. On the hard Sudoku of Step 4, blind backtracking is still searching when we stop it at 300,000 assignments while backtracking with good heuristics and propagation needs a few thousand. The same machinery appears in ML engineering: grammar- and JSON-schema-constrained decoding prunes the next-token choices of an LLM so that the output stays valid, a forward check applied one token at a time, and scheduling GPU jobs or assigning shards to machines are constraint problems handed to off-the-shelf solvers.

## Intuition

Colour the seven regions of Australia red, green or blue so that no two regions sharing a border get the same colour.

```mermaid
graph LR
    WA --- NT
    WA --- SA
    NT --- SA
    NT --- Q
    SA --- Q
    SA --- NSW
    SA --- V
    Q --- NSW
    NSW --- V
    T
```

Each region is a **variable**, {red, green, blue} is its **domain**, and each border is a **constraint** "these two differ". The picture is the **constraint graph**: one node per variable, one edge per constraint.

Try it by hand and you will discover the three ideas of this chapter without being told:

1. **Backtracking.** Assign regions one at a time, check each new colour against its already-coloured neighbours, and undo the last choice when you get stuck.
2. **Pick the hardest variable first.** SA touches five regions. Colour it early, because it is the one most likely to get stuck later (the *most constrained* variable).
3. **Propagate.** After WA = red and NT = green, SA *must* be blue, and then Q must be red, NSW green and V red. You did not search for any of this: each forced deduction followed from the constraints. Constraint propagation is exactly this, done systematically.

## The idea, precisely

### Constraint satisfaction problems

A **constraint satisfaction problem (CSP)** has three parts:

- variables X₁, ..., Xₙ;
- a domain Dᵢ for each variable: the values it may take;
- constraints, each naming some variables and the combinations of values they allow.

An **assignment** gives values to some variables. It is **consistent** if it violates no constraint, **complete** if every variable has a value, and a **solution** if it is both. In this chapter every constraint is **binary**: it involves two variables, written as a test C(Xᵢ = a, Xⱼ = b). Constraints on more variables (such as "all nine cells of a row differ") can be rewritten as binary ones (all 36 pairs differ), at some loss of pruning power.

Three problems we will solve:

| Problem | Variables | Domain | Constraints |
| --- | --- | --- | --- |
| Map colouring | regions | colours | neighbours differ |
| Sudoku | 81 cells | 1..9 (or the given digit) | the 20 *peers* of a cell (same row, column or 3×3 box) differ |
| n-queens | one per column | row of that column's queen | no two queens share a row or diagonal: rows differ and \|row₁ − row₂\| ≠ \|col₁ − col₂\| |

The search space is large: with n variables and d values there are dⁿ complete assignments, 9⁶⁴ for a Sudoku with 17 givens. The structure is what makes CSPs tractable in practice.

### Backtracking search

**Backtracking search** is depth-first search over *partial* assignments: pick an unassigned variable, try each value consistent with the current assignment, recurse, and undo when the recursion fails. Since assignment is commutative (colouring WA then NT gives the same state as NT then WA), it assigns one variable per level, so the tree has depth n and at most d branches per node.

Three choices shape it, and each has a standard heuristic:

- **Which variable next? Minimum remaining values (MRV)**: the variable with the fewest values still consistent with the assignment. If some variable has zero, MRV picks it and the dead end is found immediately instead of many levels deeper. This is Haralick and Elliott's "fail-first" principle. Ties are broken by the **degree heuristic**: the variable with the most constraints on unassigned variables.
- **Which value first? Least constraining value (LCV)**: the value that rules out the fewest choices for the neighbours. The variable must be fail-first, but the value should be succeed-first: if we need only one solution, try the value most likely to lead to one.
- **What to deduce after each assignment? Inference**, below.

### Inference: forward checking and arc consistency

**Forward checking**: after assigning X = a, delete from every unassigned neighbour Y each value b with C(X = a, Y = b) false. If a domain becomes empty, this assignment is a dead end.

Forward checking looks only one step from the variable just assigned. **Arc consistency** goes further. An arc is an ordered pair (X, Y) of variables sharing a constraint. It is **arc-consistent** if every value left in X's domain has at least one *supporting* value in Y's domain. A CSP is arc-consistent when all its arcs are. Making an arc consistent can only delete values that appear in no solution, because such a value has no partner in Y whatever else happens.

**AC-3** keeps a queue of arcs, initially all of them:

```text
while the queue is not empty:
    take an arc (X, Y)
    REVISE: delete each x in D(X) that has no y in D(Y) with C(X=x, Y=y)
    if D(X) changed:
        if D(X) is empty: fail (no solution)
        add (Z, X) for every neighbour Z of X except Y
```

The re-added arcs are exactly those whose support may have vanished: if X lost a value, a value of Z may have relied on it. AC-3 stops because each step either deletes a value or shrinks the queue, and there are finitely many values. **Cost:** with c binary constraints (2c arcs) and domains of size at most d, an arc (Z, X) is re-added only when X loses a value, so at most d times; each REVISE compares at most d² pairs; total O(c·d³).

Running AC-3 after every assignment during backtracking is called **maintaining arc consistency (MAC)**. It costs more per node than forward checking and usually visits fewer nodes.

**Arc consistency is not the same as solvability.** Three mutually adjacent regions with two colours: every arc is consistent (whatever colour X has, Y can take the other one), yet no solution exists. Arc consistency checks pairs, and this contradiction needs all three variables at once. Stronger notions (path consistency, k-consistency) catch more, at higher cost. One structural fact is worth knowing: if the constraint graph is a **tree**, arc consistency plus one pass in the right order finds a solution with no backtracking, in O(n·d²) time ([Freuder 1982](#references)). Exercise 4 implements it.

### Local search: min-conflicts

A completely different strategy: start from a complete assignment that violates constraints and repair it. **Min-conflicts** repeatedly picks a variable that is in conflict and gives it the value that conflicts with the fewest other variables, breaking ties at random. It cannot prove that no solution exists, but on many large problems it finds one very fast: Minton and colleagues solved the million-queens problem in about 50 repair steps from a greedy start and used the method to schedule observations on the Hubble Space Telescope ([Minton et al. 1992](#references)).

## Build it

The complete code is in [`src/csp_solver.py`](src/csp_solver.py). We import the problem definitions from it and write the algorithms here.

### Step 1: a CSP as data

```python
from csp_solver import AUSTRALIA, CSP, map_coloring, sudoku, show_sudoku, n_queens

aus = map_coloring(AUSTRALIA, ["red", "green", "blue"])
print(aus.variables)
print("SA neighbours:", aus.neighbors["SA"])
print("WA=red, NT=red allowed?", aus.constraint("WA", "red", "NT", "red"))
print("SA=red consistent with {WA: red}?", aus.consistent("SA", "red", {"WA": "red"}))
```

Expected output:

```text
['WA', 'NT', 'SA', 'Q', 'NSW', 'V', 'T']
SA neighbours: ['WA', 'NT', 'Q', 'NSW', 'V']
WA=red, NT=red allowed? False
SA=red consistent with {WA: red}? False
```

A `CSP` holds `variables`, `domains` (variable to list of values), `neighbors` (the constraint graph) and one function `constraint(A, a, B, b)`.

### Step 2: backtracking search with pluggable choices

```python
def backtrack(csp, select, order, inference):
    csp.stats = {"assignments": 0, "backtracks": 0}

    def recurse(assignment, domains):
        if len(assignment) == len(csp.variables):
            return dict(assignment)
        var = select(csp, assignment, domains)
        for value in order(csp, var, assignment, domains):
            if not csp.consistent(var, value, assignment):
                continue
            csp.stats["assignments"] += 1
            assignment[var] = value
            ok, new_domains = inference(csp, var, value, assignment, domains)
            if ok:
                result = recurse(assignment, new_domains)
                if result is not None:
                    return result
            del assignment[var]          # undo and try the next value
        csp.stats["backtracks"] += 1     # every value failed: a dead end
        return None

    return recurse({}, csp.copy_domains())

def select_first(csp, assignment, domains):
    return next(v for v in csp.variables if v not in assignment)

def order_as_is(csp, var, assignment, domains):
    return list(domains[var])

def no_inference(csp, var, value, assignment, domains):
    return True, domains

solution = backtrack(aus, select_first, order_as_is, no_inference)
print(solution)
print(aus.stats, "| valid:", aus.is_solution(solution))
```

Expected output:

```text
{'WA': 'red', 'NT': 'green', 'SA': 'blue', 'Q': 'red', 'NSW': 'green', 'V': 'red', 'T': 'red'}
{'assignments': 7, 'backtracks': 0} | valid: True
```

On a problem this small, any order works. `inference` returns the domains for the rest of the search: passing them down the recursion, rather than editing one shared copy, means that undoing an assignment needs no bookkeeping.

### Step 3: arc consistency

```python
from collections import deque

def revise(csp, domains, X, Y):
    removed = False
    for x in list(domains[X]):
        if not any(csp.constraint(X, x, Y, y) for y in domains[Y]):
            domains[X].remove(x)
            removed = True
    return removed

def ac3(csp, domains, queue=None):
    if queue is None:
        queue = [(X, Y) for X in csp.variables for Y in csp.neighbors[X]]
    queue = deque(queue)
    while queue:
        X, Y = queue.popleft()
        if revise(csp, domains, X, Y):
            if not domains[X]:
                return False, domains
            for Z in csp.neighbors[X]:
                if Z != Y:
                    queue.append((Z, X))
    return True, domains

triangle = map_coloring({"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B"]}, ["red", "green"])
print("triangle, 2 colours:", ac3(triangle, triangle.copy_domains()),
      "| solution:", backtrack(triangle, select_first, order_as_is, no_inference))

d = aus.copy_domains()
d["WA"], d["NT"] = ["red"], ["green"]
ok, d = ac3(aus, d)
print("after WA=red, NT=green:", d)
```

Expected output:

```text
triangle, 2 colours: (True, {'A': ['red', 'green'], 'B': ['red', 'green'], 'C': ['red', 'green']}) | solution: None
after WA=red, NT=green: {'WA': ['red'], 'NT': ['green'], 'SA': ['blue'], 'Q': ['red'], 'NSW': ['green'], 'V': ['red'], 'T': ['red', 'green', 'blue']}
```

The triangle shows the limit: AC-3 removes nothing and reports success, yet backtracking proves there is no solution. Australia shows the power: two choices and propagation fix every mainland region.

On easy Sudokus, propagation alone is enough. Here is a puzzle with 32 givens, and the result of AC-3 with no search at all:

```python
easy = ("003020600" "900305001" "001806400"
        "008102900" "700000008" "006708200"
        "002609500" "800203009" "005010300")
sd = sudoku(easy)
ok, dom = ac3(sd, sd.copy_domains())
print("cells fixed:", sum(len(v) == 1 for v in dom.values()), "of 81")
print(show_sudoku({cell: vals[0] for cell, vals in dom.items()}))
```

Expected output:

```text
cells fixed: 81 of 81
483 921 657
967 345 821
251 876 493
548 132 976
729 564 138
136 798 245
372 689 514
814 253 769
695 417 382
```

### Step 4: heuristics and inference on a hard Sudoku

Hard puzzles are designed to defeat simple propagation. On this one, AC-3 alone fixes only the 21 givens.

```python
hard = ("800000000" "003600000" "070090200"
        "050007000" "000045700" "000100030"
        "001000068" "008500010" "090000400")
sh = sudoku(hard)
print("cells fixed by AC-3:", sum(len(v) == 1 for v in ac3(sh, sh.copy_domains())[1].values()))
```

Expected output:

```text
cells fixed by AC-3: 21
```

Now the full comparison. MRV, LCV, forward checking and MAC are short functions; here are the two inference methods (the other two are in `src/`, the same as in the text above):

```python
def forward_checking(csp, var, value, assignment, domains):
    new = {v: list(vals) for v, vals in domains.items()}
    new[var] = [value]
    for n in csp.neighbors[var]:
        if n not in assignment:
            new[n] = [y for y in new[n] if csp.constraint(var, value, n, y)]
            if not new[n]:
                return False, new
    return True, new

def mac(csp, var, value, assignment, domains):
    new = {v: list(vals) for v, vals in domains.items()}
    new[var] = [value]
    return ac3(csp, new, [(n, var) for n in csp.neighbors[var] if n not in assignment])
```

`backtracking_search` in `src/` is the `backtrack` function of Step 2 with one extra argument, a limit on the number of assignments.

```python
from csp_solver import backtracking_search, SearchLimit, select_mrv, order_lcv

configs = [
    ("static order, no inference", select_first, order_as_is, no_inference),
    ("static order + forward checking", select_first, order_as_is, forward_checking),
    ("MRV, no inference", select_mrv, order_as_is, no_inference),
    ("MRV + forward checking", select_mrv, order_as_is, forward_checking),
    ("MRV + LCV + forward checking", select_mrv, order_lcv, forward_checking),
    ("MRV + MAC", select_mrv, order_as_is, mac),
]
for name, sel, order, inf in configs:
    csp = sudoku(hard)
    try:
        sol = backtracking_search(csp, sel, order, inf, limit=300_000)
        print(f"{name:32} assignments {csp.stats['assignments']:>7,}  solved: {csp.is_solution(sol)}")
    except SearchLimit:
        print(f"{name:32} gave up after 300,000 assignments")
```

Expected output:

```text
static order, no inference       gave up after 300,000 assignments
static order + forward checking  assignments 127,539  solved: True
MRV, no inference                assignments   9,192  solved: True
MRV + forward checking           assignments   9,192  solved: True
MRV + LCV + forward checking     assignments   4,262  solved: True
MRV + MAC                        assignments   3,273  solved: True
```

Read the table from the top:

- Without help, chronological backtracking discovers a contradiction only when it reaches the cell where it shows, often 30 levels below the choice that caused it.
- Forward checking alone cuts the search, but the static order still makes it fill cells left to right.
- MRV alone does as well as MRV with forward checking. That is not a coincidence: our MRV counts values consistent with the current assignment, and the moment some cell has none, MRV picks it and the dead end appears. Forward checking finds the same dead ends; it just finds them one call earlier. They differ in cost per node, not in the tree.
- LCV halves the work by trying first the digits that leave the peers most freedom.
- MAC propagates chains of consequences, so it visits the fewest nodes; each node costs a full AC-3 run, so in wall-clock time it is not always the winner. Count both.

We also check that the puzzle has exactly one solution (search for two, stop at the second):

```python
from csp_solver import count_solutions
print("solutions:", count_solutions(sudoku(hard)))
print(show_sudoku(backtracking_search(sudoku(hard), select_mrv, order_as_is, mac)))
```

Expected output:

```text
solutions: 1
812 753 649
943 682 175
675 491 283
154 237 896
369 845 721
287 169 534
521 974 368
438 526 917
796 318 452
```

### Step 5: min-conflicts on n-queens

```python
import random

def min_conflicts(csp, max_steps, rng):
    current = {v: rng.choice(csp.domains[v]) for v in csp.variables}
    for step in range(max_steps):
        conflicted = [v for v in csp.variables if csp.conflicts(v, current[v], current)]
        if not conflicted:
            return current, step
        var = rng.choice(conflicted)
        scores = {val: csp.conflicts(var, val, current) for val in csp.domains[var]}
        best = min(scores.values())
        current[var] = rng.choice([val for val, s in scores.items() if s == best])
    return None, max_steps

for n in (8, 20, 50):
    q = n_queens(n)
    sol, steps = min_conflicts(q, 2000, random.Random(0))
    print(f"{n}-queens: solved in {steps} repairs, valid: {q.is_solution(sol)}")
```

Expected output:

```text
8-queens: solved in 5 repairs, valid: True
20-queens: solved in 66 repairs, valid: True
50-queens: solved in 124 repairs, valid: True
```

`csp.conflicts(var, value, assignment)` counts the neighbours that disagree. The version in `src/` keeps the set of conflicted variables up to date instead of rescanning all n each step, which makes it fast enough for n in the hundreds. The repair count grows slowly with n, while backtracking with a static order already needs about 200,000 assignments for 20 queens (exercise 3 measures this).

## Use it

**Integer programming.** A general-purpose solver can do the same job if you write the problem as linear constraints on 0/1 variables. Let x[r, c, v] = 1 when cell (r, c) holds digit v: 729 binary variables. Each cell holds one digit, and each digit appears once per row, once per column and once per box: 4 × 81 = 324 equations, plus one per given. `scipy.optimize.milp` (which calls the HiGHS solver) finds a feasible point:

```python
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

def sudoku_milp(grid):
    idx = lambda r, c, v: 81 * r + 9 * c + v           # v in 0..8 stands for digit v + 1
    rows = []
    for a in range(9):
        for b in range(9):
            rows.append([idx(a, b, v) for v in range(9)])                     # cell (a, b)
            rows.append([idx(a, c, b) for c in range(9)])                     # row a, digit b+1
            rows.append([idx(r, a, b) for r in range(9)])                     # column a, digit b+1
            br, bc = 3 * (a // 3), 3 * (a % 3)
            rows.append([idx(br + i, bc + j, b) for i in range(3) for j in range(3)])  # box a
    A = np.zeros((len(rows), 729))
    for k, cols in enumerate(rows):
        A[k, cols] = 1
    lower = np.zeros(729)
    for cell, ch in enumerate(grid):
        if ch != "0":
            lower[idx(*divmod(cell, 9), int(ch) - 1)] = 1      # fix the givens
    res = milp(np.zeros(729), constraints=LinearConstraint(A, 1, 1),
               integrality=np.ones(729), bounds=Bounds(lower, 1))
    x = res.x.reshape(9, 9, 9).round().astype(int)
    return {9 * r + c: int(x[r, c].argmax()) + 1 for r in range(9) for c in range(9)}

ours = backtracking_search(sudoku(hard), select_mrv, order_as_is, mac)
print("milp agrees with backtracking:", sudoku_milp(hard) == ours)
```

Expected output:

```text
milp agrees with backtracking: True
```

Because the solution is unique, any correct solver must return the same grid. The trade-off is typical: the MILP formulation is generic and the solver is a mature optimised library, while the CSP solver uses what it knows about the problem. Industrial constraint solvers (for example Google's OR-Tools CP-SAT) combine both: propagation as in this chapter, plus clause learning from SAT solvers and linear relaxations from integer programming.

**Graph colouring.** For map colouring, networkx has greedy colouring heuristics. Its `"DSATUR"` strategy ([Brélaz 1979](#references)) colours next the vertex whose neighbours already use the most distinct colours, which is MRV under another name:

```python
import networkx as nx

G = nx.Graph()
G.add_nodes_from(AUSTRALIA)
G.add_edges_from((a, b) for a, ns in AUSTRALIA.items() for b in ns)
coloring = nx.greedy_color(G, strategy="DSATUR")
print(coloring, "| colours used:", len(set(coloring.values())))
```

Expected output:

```text
{'SA': 0, 'NT': 1, 'Q': 2, 'NSW': 1, 'WA': 2, 'V': 2, 'T': 0} | colours used: 3
```

Greedy colouring never backtracks, so it can use more colours than necessary on harder graphs; it is a fast heuristic, not a solver.

## Common mistakes

- **Mutating shared domains without undoing.** If forward checking edits the domains in place and a branch fails, the deleted values must be restored. Copying domains per call (as here) is simplest; real solvers keep a trail of deletions and undo them on backtrack.
- **Computing MRV on the original domains.** Without inference the domains never shrink, so "fewest values in the domain" is meaningless; count the values *consistent with the assignment*, or run forward checking so the domains reflect it.
- **Treating arc consistency as a solver.** AC-3 succeeding does not mean a solution exists (the two-colour triangle). Use it to prune, then search.
- **Re-adding the wrong arcs.** When D(X) shrinks, it is the arcs *into* X, (Z, X), that must be rechecked, not the arcs out of X. Getting this backwards leaves the CSP not arc-consistent without any error.
- **Trusting min-conflicts on unsolvable problems.** Local search cannot say "no solution"; it just runs out of steps. If you need a proof, use complete search.

## Summary

- A CSP is variables, domains and constraints; a solution is a complete, consistent assignment. Binary constraints form a constraint graph.
- Backtracking search assigns one variable per level and undoes on failure. MRV (fail-first) chooses the variable, LCV (succeed-first) orders its values.
- Forward checking prunes neighbours of the variable just assigned. AC-3 makes every arc consistent in O(c·d³); maintaining it during search is MAC.
- Arc consistency prunes only values in no solution, but does not prove solvability; tree-structured CSPs are solvable in O(n·d²) without backtracking.
- Min-conflicts repairs a complete assignment and solves large n-queens and scheduling problems fast, but cannot prove unsatisfiability.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next, reasoning with facts and rules instead of values: [4.6 Logic and knowledge representation](../06-logic-and-knowledge-representation/README.md).

## References

- Golomb, S. W., Baumert, L. D. (1965). Backtrack programming. *Journal of the ACM*, 12(4), 516–524. https://doi.org/10.1145/321296.321300
- Waltz, D. (1975). Understanding line drawings of scenes with shadows. In P. H. Winston (ed.), *The Psychology of Computer Vision*, McGraw-Hill, 19–91.
- Mackworth, A. K. (1977). Consistency in networks of relations. *Artificial Intelligence*, 8(1), 99–118. https://doi.org/10.1016/0004-3702(77)90007-8
- Haralick, R. M., Elliott, G. L. (1980). Increasing tree search efficiency for constraint satisfaction problems. *Artificial Intelligence*, 14(3), 263–313. https://doi.org/10.1016/0004-3702(80)90051-X
- Freuder, E. C. (1982). A sufficient condition for backtrack-free search. *Journal of the ACM*, 29(1), 24–32. https://doi.org/10.1145/322290.322292
- Minton, S., Johnston, M. D., Philips, A. B., Laird, P. (1992). Minimizing conflicts: a heuristic repair method for constraint satisfaction and scheduling problems. *Artificial Intelligence*, 58(1–3), 161–205. https://doi.org/10.1016/0004-3702(92)90007-K
- Brélaz, D. (1979). New methods to color the vertices of a graph. *Communications of the ACM*, 22(4), 251–256. https://doi.org/10.1145/359094.359101
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapter 6 (constraint satisfaction problems).
- SciPy documentation, `scipy.optimize.milp`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html
