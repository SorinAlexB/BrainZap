# 4.2 Heuristic search and A*

> Track: **Core** · Time: ~75 min · Prerequisites: [4.1 Intelligent agents and uninformed search](../01-agents-and-uninformed-search/README.md)
>
> You will be able to: write A* search, prove that a heuristic such as Manhattan distance is admissible and consistent, explain why that makes A* optimal, and measure how much a better heuristic saves.

**Origin.** A* was published in 1968 by Peter Hart, Nils Nilsson and Bertram Raphael of the Stanford Research Institute, who needed path planning for the mobile robot Shakey; the paper also proved that A* finds optimal paths when its estimates never overestimate ([Hart, Nilsson & Raphael 1968](#references)).

## Why this matters

Uniform-cost search ([4.1](../01-agents-and-uninformed-search/README.md)) spreads out in every direction like a ripple, including directly away from the goal. On the 18-move 8-puzzle from 4.1 it expanded 26,432 nodes. With a good estimate of the remaining distance, A* solves it after expanding 158. That gap, a factor of a hundred and growing exponentially with depth, is the difference between a route planner that answers instantly and one that times out. The same idea runs through modern systems: DeepCubeA solved Rubik's cube by running a weighted A* search guided by a heuristic learned by a neural network ([Agostinelli et al. 2019](#references)), and value models that score partial LLM reasoning chains play exactly the role of a heuristic h(n) in search over thoughts.

## Intuition

You are in a city looking for the station. You do not know the streets, but you can see a tower next to the station. A sensible rule: at every junction, extend the route whose *distance walked so far plus straight-line distance from its end to the tower* is smallest. Straight-line distance can never exceed the real walking distance, so it never tricks you into abandoning a good route; and it stops you wandering away from the tower.

That rule is A*. Write

```text
f(n) = g(n) + h(n)
       g(n): cost of the path from the start to node n (known exactly)
       h(n): estimated cost from n to the nearest goal (the heuristic)
       f(n): estimated cost of the cheapest solution through n
```

and always expand the frontier node with the smallest f. Two relatives use only one of the terms:

| Search | Priority | Behaviour |
| --- | --- | --- |
| Uniform-cost | f = g | optimal, but blind to where the goal is |
| Greedy best-first | f = h | heads straight for the goal; fast, not optimal |
| A* | f = g + h | optimal if h never overestimates; focused |

## The idea, precisely

### Admissible and consistent heuristics

Let h\*(n) be the true cost of the cheapest path from n to a goal.

- h is **admissible** if h(n) ≤ h\*(n) for every n: it never overestimates.
- h is **consistent** (or monotone) if h(goal) = 0 and, for every action a from n to n′ with cost c(n, a, n′),

```text
h(n) <= c(n, a, n') + h(n')
```

This is a triangle inequality: the estimate from n cannot beat stepping to n′ and then using the estimate from there. Consistency implies admissibility: along the cheapest path n = n₀, n₁, ..., n_k = goal, add up h(nᵢ) − h(nᵢ₊₁) ≤ c(nᵢ, nᵢ₊₁); the sum telescopes to h(n) − h(goal) ≤ h\*(n).

### Two heuristics for the 8-puzzle

- **h₁, misplaced tiles:** the number of tiles (not counting the blank) that are not on their goal square.
- **h₂, Manhattan distance:** for each tile, the number of rows plus the number of columns between its square and its goal square, summed over the 8 tiles.

For the state below, h₁ = 5 (tiles 8, 5, 4, 1, 7 are misplaced) and h₂ = 3 + 1 + 1 + 3 + 2 = 10 (tile 8 is 2 rows and 1 column from home, and so on).

```text
start      goal
8 2 3      1 2 3
5 _ 6      4 5 6
4 1 7      7 8 _
```

**Claim: h₂ is admissible and consistent.** A move slides one tile into the adjacent blank square, so exactly one tile changes position, by exactly one row or one column. That tile's Manhattan distance changes by exactly 1 (up or down), and every other tile's distance is unchanged, so h₂ changes by exactly ±1 per move. Each move costs 1, therefore h₂(n) ≤ 1 + h₂(n′): h₂ is consistent. At the goal every tile is home, so h₂(goal) = 0. A solution of k moves can lower h₂ by at most k, from h₂(n) to 0, so it needs k ≥ h₂(n): h₂ is admissible. The same argument shows h₁ is admissible and consistent: one move changes the status of at most one tile.

**Where such heuristics come from: relaxed problems.** h₂ is the *exact* cost of an easier puzzle in which a tile may slide onto any adjacent square, occupied or not. h₁ is the exact cost of a puzzle in which a tile may jump straight to its goal. Removing rules only adds actions, so the cheapest solution of the relaxed problem is never more expensive than the real one: the exact cost of a relaxed problem is always an admissible heuristic, and it is consistent too, because it is a true shortest-path distance (which satisfies the triangle inequality) in a graph that contains every real move.

The same reasoning on the maze: every step moves one cell and costs at least 1 (mud costs 5), so the Manhattan distance to the goal, |Δrow| + |Δcol|, is admissible and consistent there too.

### Why A* is optimal

**Theorem.** If h is admissible, the first goal node that A* takes off the frontier is on a cheapest path.

**Proof.** Let C\* be the optimal cost and suppose A* is about to take out a goal node G₂ with g(G₂) > C\*. Since h(G₂) = 0, f(G₂) = g(G₂) > C\*. Before any optimal goal has been removed, some node n on an optimal path is on the frontier with its optimal g(n) (the start is such a node, and expanding one adds the next). Then

```text
f(n) = g(n) + h(n) <= g(n) + h*(n) = C* < f(G2)
```

so A* would take out n before G₂: contradiction. ∎

With a consistent h, f never decreases along a path: f(n′) = g(n) + c + h(n′) ≥ g(n) + h(n) = f(n). So A* takes nodes out in non-decreasing order of f, and the first time it takes out a state, it has found the cheapest path to that state; it never needs to reopen a state. With an admissible but inconsistent h, a cheaper path to an expanded state can turn up later. Our implementation then puts the state back on the frontier, which keeps A* optimal (exercise 3 builds such a heuristic and tests this).

### Better heuristics expand fewer nodes

A* with a consistent heuristic expands every node with f(n) < C\*, that is, every n with h(n) < C\* − g(n), and none with f(n) > C\*. If h₂(n) ≥ h₁(n) everywhere (h₂ **dominates** h₁), every node expanded with h₂ is also expanded with h₁, apart from nodes whose f equals C\* exactly (which depends on tie-breaking). So among admissible heuristics, larger is better, as long as it is cheap to compute.

A handy summary number is the **effective branching factor** b\*: if A* expands N nodes to find a solution at depth d, b\* is the branching factor that a uniform tree of depth d would need to hold N + 1 nodes:

```text
N + 1 = 1 + b* + (b*)^2 + ... + (b*)^d
```

A good heuristic has b\* close to 1.

### Trading optimality for speed

**Weighted A\*** uses f = g + w·h with w > 1. It no longer guarantees optimality, but if h is admissible its solution costs at most w·C\* ([Pohl 1970](#references)), and it often expands far fewer nodes.

## Build it

The code is in [`src/heuristic_search.py`](src/heuristic_search.py). It contains the `GridMaze` and `EightPuzzle` problems from 4.1 so this chapter runs on its own.

### Step 1: the two 8-puzzle heuristics

```python
from heuristic_search import GOAL_8, EightPuzzle, GridMaze, Node, SearchResult, draw_path

def misplaced_tiles(state, goal=GOAL_8):
    return sum(1 for s, g in zip(state, goal) if s != 0 and s != g)

def manhattan(state, goal=GOAL_8):
    where = {t: divmod(i, 3) for i, t in enumerate(goal)}   # tile -> (row, col)
    total = 0
    for i, t in enumerate(state):
        if t != 0:
            r, c = divmod(i, 3)
            gr, gc = where[t]
            total += abs(r - gr) + abs(c - gc)
    return total

start = (8, 2, 3,
         5, 0, 6,
         4, 1, 7)
print("h1 =", misplaced_tiles(start), " h2 =", manhattan(start))
```

Expected output:

```text
h1 = 5  h2 = 10
```

The true distance is 18 moves, so both are well below it, as admissibility requires.

### Step 2: one best-first search for all three algorithms

UCS, greedy search and A* differ only in the priority f. So we write the search once and pass f in. As in 4.1, a cheaper path to a state pushes a fresh entry, and stale entries are skipped when they come out.

```python
import heapq
import itertools

def best_first_search(problem, f):
    root = Node(problem.initial)
    tie = itertools.count()
    frontier = [(f(root), next(tie), root)]
    best_g = {root.state: 0}
    expanded = generated = 0
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.g > best_g[node.state]:
            continue                                   # stale entry
        if problem.is_goal(node.state):
            return SearchResult(node, expanded, generated)
        expanded += 1
        for a in problem.actions(node.state):
            s2 = problem.result(node.state, a)
            g2 = node.g + problem.action_cost(node.state, a, s2)
            generated += 1
            if g2 < best_g.get(s2, float("inf")):     # new state, or a cheaper path
                best_g[s2] = g2
                child = Node(s2, node, a, g2)
                heapq.heappush(frontier, (f(child), next(tie), child))
    return SearchResult(None, expanded, generated)

def uniform_cost_search(problem):
    return best_first_search(problem, lambda n: n.g)

def greedy_best_first_search(problem, h):
    return best_first_search(problem, lambda n: h(n.state))

def astar_search(problem, h):
    def f(n):
        hn = h(n.state)
        return (n.g + hn, hn)       # ties on f: prefer the node nearer the goal
    return best_first_search(problem, f)
```

The tuple `(g + h, h)` is a tie-breaking rule. Many nodes share the same f (on an open grid, often hundreds); preferring the one with smaller h, which is further along, finds one of the optimal paths sooner. It changes the count of expanded nodes, never the cost of the answer.

### Step 3: a maze with a trap

A wall forms a cup that opens toward the start, and a strip of mud (`~`, cost 5) guards the goal. The heuristic is Manhattan distance to G.

```python
maze = GridMaze([
    "###################",
    "#.................#",
    "#...#########~~...#",
    "#...........#~~...#",
    "#S..........#~~..G#",
    "#...........#~~...#",
    "#...#########~~...#",
    "#.................#",
    "###################",
])
gr, gc = maze.goal
h_maze = lambda s: abs(s[0] - gr) + abs(s[1] - gc)

for name, r in [("UCS", uniform_cost_search(maze)),
                ("greedy", greedy_best_first_search(maze, h_maze)),
                ("A*", astar_search(maze, h_maze))]:
    print(f"{name}: cost {r.cost}, expanded {r.expanded}")
    print(draw_path(maze, r.node.path_states()))
```

Expected output (`*` is the path on floor, `+` on mud):

```text
UCS: cost 22, expanded 91
###################
#***************..#
#*..#########~~*..#
#*..........#~~*..#
#S..........#~~**G#
#...........#~~...#
#...#########~~...#
#.................#
###################
greedy: cost 38, expanded 54
###################
#..***********....#
#..*#########+~...#
#..*........#+~...#
#S**........#++**G#
#...........#~~...#
#...#########~~...#
#.................#
###################
A*: cost 22, expanded 56
###################
#..*************..#
#..*#########~~*..#
#..*........#~~*..#
#S**........#~~**G#
#...........#~~...#
#...#########~~...#
#.................#
###################
```

Greedy search runs into the cup (h shrinks as it goes right), backs out, and then wades straight through the mud because h ignores cost: 38 seconds. UCS and A* both find a 22-second route, but A* expands 56 nodes against 91. Greedy expands the fewest (the drawing shows only the final path, which never enters the cup; the 54 expanded nodes include it), and on harder problems the gap in solution quality grows (next step).

### Step 4: the 8-puzzle, three ways

To compare fairly we need puzzles with known optimal length. We scramble the goal with random moves, solve each scramble optimally, and keep 10 puzzles each with optimal lengths 8, 12, 16 and 20. Then we average the nodes expanded and compute b\*.

```python
import random
from heuristic_search import scramble, effective_branching_factor

rng = random.Random(0)
depths = (8, 12, 16, 20)
puzzles = {d: [] for d in depths}
while any(len(v) < 10 for v in puzzles.values()):
    s = scramble(rng.randint(8, 60), rng)
    d = astar_search(EightPuzzle(s), manhattan).cost
    if d in puzzles and len(puzzles[d]) < 10:
        puzzles[d].append(s)

print(f"{'d':>3} | {'UCS':>7} {'A*(h1)':>7} {'A*(h2)':>7} | {'b* UCS':>6} {'h1':>5} {'h2':>5} | greedy length")
for d in depths:
    means = []
    for search in (uniform_cost_search,
                   lambda p: astar_search(p, misplaced_tiles),
                   lambda p: astar_search(p, manhattan)):
        means.append(sum(search(EightPuzzle(s)).expanded for s in puzzles[d]) / 10)
    bstar = [effective_branching_factor(m, d) for m in means]
    greedy_len = sum(greedy_best_first_search(EightPuzzle(s), manhattan).cost for s in puzzles[d]) / 10
    print(f"{d:>3} | {means[0]:>7.0f} {means[1]:>7.0f} {means[2]:>7.0f} | "
          f"{bstar[0]:>6.2f} {bstar[1]:>5.2f} {bstar[2]:>5.2f} | {greedy_len:.1f}")
```

Expected output:

```text
  d |     UCS  A*(h1)  A*(h2) | b* UCS    h1    h2 | greedy length
  8 |     240      14       9 |   1.79  1.12  1.03 | 8.2
 12 |    1794      78      24 |   1.74  1.27  1.11 | 17.2
 16 |   10219     401      65 |   1.68  1.33  1.15 | 33.8
 20 |   46443    2307     252 |   1.63  1.38  1.21 | 38.0
```

Read it row by row. All three searches return the same optimal length d. The effective branching factor stays around 1.6 to 1.8 for UCS, 1.1 to 1.4 with h₁ and 1.0 to 1.2 with h₂, and because work grows like (b\*)ᵈ these small differences compound: at d = 20, h₂ expands 184 times fewer nodes than UCS and 9 times fewer than h₁, as dominance predicts. Greedy search with h₂ is faster still, but its solutions are near-optimal on the shallow puzzles but about twice as long as necessary at depths 16 and 20.

### Step 5: check the answer and the heuristic

The 8-puzzle's hardest positions need 31 moves (4.1, exercise 4). A* with h₂ proves it for one of them, and we replay the plan to make sure it is legal.

```python
hardest = EightPuzzle((8, 6, 7, 2, 5, 4, 3, 0, 1))
r = astar_search(hardest, manhattan)
s = hardest.initial
for a in r.actions:
    assert a in hardest.actions(s)
    s = hardest.result(s, a)
print(len(r.actions), "moves, reaches goal:", hardest.is_goal(s), "| h2 at start:", manhattan(hardest.initial),
      "| expanded:", r.expanded)
```

Expected output:

```text
31 moves, reaches goal: True | h2 at start: 21 | expanded: 6744
```

Even for the hardest instance, Manhattan distance underestimates by 10 moves: it ignores that tiles block each other. Stronger admissible heuristics, such as pattern databases that store exact solution costs for subsets of the tiles ([Culberson & Schaeffer 1998](#references)), close more of this gap.

## Use it

networkx implements A* for explicit graphs: `nx.astar_path(G, source, target, heuristic, weight)`, where the heuristic is a function of two nodes. Build the mud maze as a weighted graph and compare.

```python
import networkx as nx
from heuristic_search import TERRAIN_COST

G = nx.DiGraph()
for r in range(maze.height):
    for c in range(maze.width):
        if maze.cell((r, c)) != "#":
            for a in maze.actions((r, c)):
                t = maze.result((r, c), a)
                G.add_edge((r, c), t, weight=TERRAIN_COST[maze.cell(t)])

manh = lambda u, v: abs(u[0] - v[0]) + abs(u[1] - v[1])
path = nx.astar_path(G, maze.initial, maze.goal, heuristic=manh, weight="weight")
cost = nx.path_weight(G, path, weight="weight")
print("networkx A*:", cost, "| ours:", astar_search(maze, h_maze).cost)
```

Expected output:

```text
networkx A*: 22 | ours: 22
```

The two may return different paths of equal cost (they break ties differently); the tests compare costs on 200 random mazes. As in 4.1, the library needs the whole graph in memory, which is fine for road maps and impossible for the 24-puzzle's roughly 10²⁵ states. For those you write A* over generated states, as here, or its memory-light cousin IDA\* (exercise 5).

## Common mistakes

- **An inadmissible heuristic.** Multiplying Manhattan distance by the mud cost "to be safe" makes it overestimate on floor cells, and A* may return a costlier path with no warning. Prove h ≤ h\* before trusting optimality. If speed matters more, use weighted A\* knowingly: its bound w·C\* tells you what you gave up.
- **Testing the goal when it is generated.** A\* has the same rule as UCS: stop when a goal node is *taken out* of the frontier, or the proof above does not apply.
- **Never reopening states with an inconsistent heuristic.** If you skip every state already expanded, an admissible but inconsistent h can return a suboptimal path. Either use a consistent h (Manhattan is) or allow reopening, as `best_first_search` does.
- **A heuristic that is costly to compute.** h is called for every generated node. A heuristic that halves the nodes but takes ten times longer per node is a loss. Time it, do not just count nodes.
- **Expecting A\* to fix memory.** A\* keeps every generated node, so on hard problems it runs out of memory before time. IDA\* or weighted A\* are the usual remedies.

## Summary

- A\* expands the frontier node with the smallest f(n) = g(n) + h(n); UCS uses g alone, greedy best-first h alone.
- Admissible: h never overestimates; then the first goal A\* removes is optimal. Consistent: h(n) ≤ c(n, a, n′) + h(n′), which also means no state is ever reopened.
- Manhattan distance on the 8-puzzle changes by exactly 1 per move and is 0 at the goal, so it is consistent and admissible; exact costs of relaxed problems always are.
- A dominating admissible heuristic expands fewer nodes: on 20-move puzzles, about 250 nodes with Manhattan against 2,300 with misplaced tiles and 46,000 with none.
- Weighted A\* (f = g + w·h) trades a cost bound of w·C\* for speed; IDA\* trades time for memory.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Searches against an opponent need a different idea: [4.3 Game playing: minimax and alpha-beta](../03-adversarial-search/README.md).

## References

- Hart, P. E., Nilsson, N. J., Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100–107. https://doi.org/10.1109/TSSC.1968.300136
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapter 3, Sections 3.5–3.6 (informed search, heuristic functions).
- Pohl, I. (1970). Heuristic search viewed as path finding in a graph. *Artificial Intelligence*, 1(3–4), 193–204. https://doi.org/10.1016/0004-3702(70)90007-X
- Korf, R. E. (1985). Depth-first iterative-deepening: An optimal admissible tree search. *Artificial Intelligence*, 27(1), 97–109. https://doi.org/10.1016/0004-3702(85)90084-0 (introduces IDA\*)
- Culberson, J. C., Schaeffer, J. (1998). Pattern databases. *Computational Intelligence*, 14(3), 318–334. https://doi.org/10.1111/0824-7935.00065
- Agostinelli, F., McAleer, S., Shmakov, A., Baldi, P. (2019). Solving the Rubik's cube with deep reinforcement learning and search. *Nature Machine Intelligence*, 1, 356–363. https://doi.org/10.1038/s42256-019-0070-z
- NetworkX documentation, `astar_path`. https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.shortest_paths.astar.astar_path.html
