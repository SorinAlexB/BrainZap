# 4.1 Intelligent agents and uninformed search

> Track: **Core** · Time: ~75 min · Prerequisites: [1.4 Graphs, BFS, DFS, and shortest paths](../../01-cs-foundations/04-graphs-and-search/README.md), [0.5 Functions, classes, and modules](../../00-start-here/05-python-functions-classes-modules/README.md)
>
> You will be able to: describe an AI system as an agent in an environment, turn a task into a search problem, and implement and compare breadth-first, uniform-cost, depth-first and iterative-deepening search on mazes and the 8-puzzle.

**Origin.** Breadth-first search was first published by Edward F. Moore in 1959 to find shortest routes through mazes ([Moore 1959](#references)); Konrad Zuse had described it in 1945, but that work stayed unpublished until 1972; the cheapest-path variant, uniform-cost search, is Edsger Dijkstra's algorithm of the same year ([Dijkstra 1959](#references)); iterative deepening was analysed by Richard Korf in 1985 ([Korf 1985](#references)). The habit of describing every AI system as an *agent* that perceives and acts is the organising idea of Russell and Norvig's textbook ([Russell & Norvig 2020](#references)).

## Why this matters

An LLM "agent" that books a trip, a robot vacuum, and a chess engine all face the same question at every step: given what I perceive, which action next? When the world is known and the effects of actions are predictable, the answer is *search*: imagine sequences of actions, and pick one that reaches the goal. Search is also inside modern ML: beam search decodes text, Monte Carlo tree search picks moves in AlphaGo ([4.4](../04-monte-carlo-tree-search/README.md)), and "Tree of Thoughts" runs breadth-first and depth-first search over partial LLM reasoning steps ([Yao et al. 2023](#references)). If you cannot say which search you are running, you cannot predict whether it finds the best answer, or whether it runs out of memory first.

## Intuition

### Agents

An **agent** is anything that maps a history of **percepts** (what its sensors report) to **actions** (what its actuators do). A thermostat is a tiny agent; so is a chatbot that calls tools. We judge an agent by a **performance measure** on the *environment*, not on what the agent thinks of itself: a vacuum robot should be scored on how clean the floor is, not on how much it sucks (a robot rewarded for sucking can suck forever on one spot).

A quick checklist for any agent task is **PEAS**: Performance measure, Environment, Actuators, Sensors. Then classify the environment, because each property changes which methods work:

| Property | One end | Other end | What it changes |
| --- | --- | --- | --- |
| Observable | fully: the agent sees the whole state | partially: it must remember or infer | partial needs internal state (memory, beliefs) |
| Agents | single | multi (opponents, teammates) | opponents need game search ([4.3](../03-adversarial-search/README.md)) |
| Outcomes | deterministic: action fixes the next state | nondeterministic or stochastic | randomness needs plans with branches, or probabilities |
| Episodes | episodic: each decision stands alone | sequential: decisions affect the future | sequential needs look-ahead |
| Change | static: world waits while you think | dynamic | dynamic punishes slow deliberation |
| Values | discrete | continuous | continuous needs other tools (calculus, sampling) |

Agents come in rising levels of sophistication: a **simple reflex** agent maps the current percept straight to an action with if-then rules; a **model-based** agent keeps an internal state of the parts of the world it cannot see; a **goal-based** agent imagines the results of actions and picks ones that reach a goal; a **utility-based** agent picks the action with the best expected score when goals can be met in better or worse ways. Any of them can be a **learning** agent that improves its parts from experience. This chapter builds the simplest goal-based agent: search for a plan, then execute it.

### Search

Here is a maze. `S` is the start, `G` the goal, `#` is wall, `.` is floor (1 second to cross) and `~` is mud (5 seconds).

```text
###########
#S~~~~~~~G#
#.#######.#
#.........#
#.........#
###########
```

There are two sensible routes: straight through the mud (8 moves, 7 mud cells, 7·5 + 1 = 36 seconds) or around the bottom (12 moves, 12 seconds). "Best" depends on what you count. Search algorithms differ in exactly one decision: **which partial route to extend next**.

- **Breadth-first** extends the shortest route (in moves) first, so it finds the mud route: fewest moves.
- **Uniform-cost** extends the cheapest route (in seconds) first, so it finds the bottom route: least time.
- **Depth-first** keeps extending the newest route until it is stuck, then backs up. It finds *a* route, with no promise about which.

## The idea, precisely

### A search problem

A **search problem** has five parts:

1. a set of **states** and an **initial state** s₀ (a maze cell; an arrangement of tiles);
2. `actions(s)`: the actions legal in state s;
3. a **transition model** `result(s, a)`: the state after doing a in s;
4. a **goal test** `is_goal(s)`;
5. an **action cost** `c(s, a, s')` > 0.

A **solution** is a sequence of actions from s₀ to a goal state; an **optimal** solution has the least total cost. The states and actions form a directed graph, the **state space**, but we almost never build it: it can be astronomically large (the 8-puzzle has 181,440 reachable states, chess more than 10⁴⁰). We generate it on demand.

### Nodes, the frontier, and the reached set

A **search node** is a bookkeeping record: a state plus the parent node, the action that led here, the path cost **g(n)** from the start, and the depth. Different nodes can hold the same state (two routes to one cell). All search algorithms share one loop:

```text
frontier = [node for the initial state]
while frontier is not empty:
    n = take a node out of the frontier      <- the only real difference
    if n's state is a goal: return the path to n
    for each child of n: add it to the frontier (unless we have seen its state)
return failure
```

The **frontier** holds generated-but-not-expanded nodes. The **reached set** remembers states already seen, so a search does not loop or redo work; keeping it is called **graph search**, dropping it is **tree-like search**. The choice of frontier gives the algorithm:

| Algorithm | Frontier | Takes out |
| --- | --- | --- |
| Breadth-first (BFS) | FIFO queue | the shallowest node |
| Uniform-cost (UCS) | priority queue on g(n) | the cheapest node |
| Depth-first (DFS) | LIFO stack | the deepest node |
| Depth-limited | LIFO stack, nodes at depth ℓ not expanded | the deepest node above the limit |
| Iterative deepening (IDS) | depth-limited with ℓ = 0, 1, 2, ... | as above, restarted with a deeper limit |

### Properties

Write **b** for the branching factor (most actions in any state), **d** for the depth of the shallowest goal, **m** for the maximum depth of the space, **C\*** for the optimal cost and **ε** for the smallest action cost.

| | BFS | UCS | DFS | IDS |
| --- | --- | --- | --- | --- |
| Complete (finds a solution if one exists)? | yes¹ | yes¹ ² | no³ | yes¹ |
| Optimal? | for equal costs | yes | no | for equal costs |
| Time | O(bᵈ) | O(b^(1+⌊C\*/ε⌋)) | O(bᵐ) | O(bᵈ) |
| Memory | O(bᵈ) | O(b^(1+⌊C\*/ε⌋)) | O(b·m) | O(b·d) |

¹ if b is finite. ² if every cost is at least ε > 0. ³ DFS can run forever down an infinite path; it is complete on finite spaces if it avoids cycles.

Three of these entries deserve a derivation.

**BFS memory.** In a tree where every node has b children, BFS must hold the whole layer at depth d before it gets past it: bᵈ nodes. Generating everything up to depth d costs b + b² + ... + bᵈ = O(bᵈ). At b = 10 and d = 12 that is about 10¹² nodes; memory runs out long before time does.

**Why BFS can test the goal early but UCS cannot.** BFS takes nodes out in order of depth, so the first goal *generated* already has the fewest actions: stop at once. UCS must wait until a goal is *taken out* of the priority queue. A goal generated through an expensive last step may sit in the queue while a cheaper route is still being built. Take edges S→A (cost 1), A→G (cost 10), S→B (cost 5), B→G (cost 1). UCS expands S, then A (g = 1), which generates G at cost 11; but the route through B costs 6, and B is expanded only next. When the goal is taken out, every node still in the queue has cost ≥ its cost, and costs only grow along a path, so nothing cheaper can come later. That is the optimality proof of UCS, and it needs costs ≥ 0.

**Why iterative deepening is cheap.** IDS repeats work: with limits 0, 1, ..., d, a node at depth k is expanded once per limit above k. On a uniform tree the bottom layer dominates, so the repetition costs only a constant factor. Expansions with one limit d: 1 + b + ... + b^(d−1). With all limits up to d: Σₖ (d − k)·bᵏ. Their ratio approaches b/(b − 1): 11% extra work at b = 10, double at b = 2. In return memory drops from O(bᵈ) to O(b·d). Exercise 5 checks this ratio against the code. Korf proved that, among brute-force searches, IDS is asymptotically optimal in time, space, and solution length ([Korf 1985](#references)).

## Build it

The full code is in [`src/uninformed_search.py`](src/uninformed_search.py). We import the problem definitions and write each algorithm inline.

### Step 1: an agent in a two-square world

The smallest agent: a vacuum cleaner in a world with squares A and B. It perceives (location, dirty or clean) and its rules use only the current percept, so it is a simple reflex agent. We score +1 for each clean square after every step.

```python
from uninformed_search import reflex_vacuum_agent, run_vacuum_world

trace, score = run_vacuum_world(reflex_vacuum_agent, {"A": True, "B": True}, steps=4)
for percept, action in trace:
    print(percept, "->", action)
print("score:", score)
```

Expected output:

```text
('A', 'Dirty') -> Suck
('A', 'Clean') -> Right
('B', 'Dirty') -> Suck
('B', 'Clean') -> Left
score: 6
```

After step 4 the agent keeps shuttling between clean squares forever, because a reflex agent has no memory of having cleaned. A model-based agent would remember and stop. For tasks where many actions must be chained toward a goal we need search.

### Step 2: problems as classes

A problem is an object with `initial`, `actions(s)`, `result(s, a)`, `is_goal(s)` and `action_cost(s, a, s2)`. `GridMaze` reads the maze from strings (a state is a `(row, col)` pair; entering a cell costs 1, or 5 for mud) and `EightPuzzle` stores a board as a 9-tuple read row by row with 0 for the blank (an action names the direction the blank moves). A `Node` stores state, parent, action, path cost and depth, and `expand(problem, node)` yields its children.

```python
from uninformed_search import (GridMaze, EightPuzzle, Node, SearchResult, expand,
                               draw_path, is_valid_solution)

maze = GridMaze([
    "###########",
    "#S~~~~~~~G#",
    "#.#######.#",
    "#.........#",
    "#.........#",
    "###########",
])
print("start", maze.initial, "goal", maze.goal)
print("actions at start:", maze.actions(maze.initial))
print([(c.state, c.action, c.path_cost) for c in expand(maze, Node(maze.initial))])
```

Expected output:

```text
start (1, 1) goal (1, 9)
actions at start: ['Down', 'Right']
[((2, 1), 'Down', 1), ((1, 2), 'Right', 5)]
```

### Step 3: breadth-first search

A FIFO queue, a reached set, and the early goal test. We count **expanded** nodes (a measure of time) and the largest frontier (a measure of memory).

```python
from collections import deque

def breadth_first_search(problem):
    root = Node(problem.initial)
    if problem.is_goal(root.state):
        return SearchResult(root)
    frontier = deque([root])
    reached = {root.state}
    expanded, max_frontier = 0, 1
    while frontier:
        node = frontier.popleft()
        expanded += 1
        for child in expand(problem, node):
            if problem.is_goal(child.state):
                return SearchResult(child, expanded, max_frontier)
            if child.state not in reached:
                reached.add(child.state)
                frontier.append(child)
        max_frontier = max(max_frontier, len(frontier))
    return SearchResult(None, expanded, max_frontier)

r = breadth_first_search(maze)
print(len(r.actions), "moves, cost", r.cost)
print(draw_path(maze, r.node.path_states()))
```

Expected output (`*` marks the route on floor, `+` on mud):

```text
8 moves, cost 36
###########
#S+++++++G#
#.#######.#
#.........#
#.........#
###########
```

### Step 4: uniform-cost search

A priority queue keyed on g(n). Python's `heapq` has no "decrease key", so when we find a cheaper route to a state we push a new entry and skip stale ones when they come out. The counter breaks ties so `heapq` never has to compare two nodes.

```python
import heapq
import itertools

def uniform_cost_search(problem):
    root = Node(problem.initial)
    counter = itertools.count()
    frontier = [(0, next(counter), root)]
    best_cost = {root.state: 0}
    expanded, max_frontier = 0, 1
    while frontier:
        g, _, node = heapq.heappop(frontier)
        if g > best_cost[node.state]:
            continue                       # stale entry
        if problem.is_goal(node.state):    # late goal test
            return SearchResult(node, expanded, max_frontier)
        expanded += 1
        for child in expand(problem, node):
            if child.path_cost < best_cost.get(child.state, float("inf")):
                best_cost[child.state] = child.path_cost
                heapq.heappush(frontier, (child.path_cost, next(counter), child))
        max_frontier = max(max_frontier, len(frontier))
    return SearchResult(None, expanded, max_frontier)

r = uniform_cost_search(maze)
print(len(r.actions), "moves, cost", r.cost)
print(draw_path(maze, r.node.path_states()))
```

Expected output:

```text
12 moves, cost 12
###########
#S~~~~~~~G#
#*#######*#
#*********#
#.........#
###########
```

### Step 5: depth-first and iterative deepening

Depth-first search here is the memory-light, tree-like version: it remembers only the nodes on the stack, and skips a child only if that state is already on the child's own path (a cycle). `limit` turns it into depth-limited search, and `cutoff` records whether the limit stopped it, which is how iterative deepening knows to try again.

```python
def on_path(node, state):
    while node is not None:
        if node.state == state:
            return True
        node = node.parent
    return False

def depth_limited_search(problem, limit=float("inf")):
    frontier = [Node(problem.initial)]      # a stack
    expanded, max_frontier, cutoff = 0, 1, False
    while frontier:
        node = frontier.pop()
        if problem.is_goal(node.state):
            return SearchResult(node, expanded, max_frontier, cutoff)
        if node.depth >= limit:
            cutoff = True
            continue
        expanded += 1
        children = [c for c in expand(problem, node) if not on_path(node, c.state)]
        frontier.extend(reversed(children))  # try the first action first
        max_frontier = max(max_frontier, len(frontier))
    return SearchResult(None, expanded, max_frontier, cutoff)

def iterative_deepening_search(problem, max_depth=100):
    total, peak = 0, 0
    for limit in range(max_depth + 1):
        r = depth_limited_search(problem, limit)
        total, peak = total + r.expanded, max(peak, r.max_frontier)
        if r.found or not r.cutoff:
            return SearchResult(r.node, total, peak, r.cutoff, {"depth_limit": limit})
    return SearchResult(None, total, peak, True)

r = depth_limited_search(maze)
print("DFS:", len(r.actions), "moves, cost", r.cost)
print(draw_path(maze, r.node.path_states()))
r = iterative_deepening_search(maze)
print("IDS:", len(r.actions), "moves, cost", r.cost, "found at limit", r.extra["depth_limit"])
```

Expected output:

```text
DFS: 20 moves, cost 20
###########
#S~~~~~~~G#
#*#######*#
#*********#
#********.#
###########
IDS: 8 moves, cost 36 found at limit 8
```

DFS prefers `Down` (the first action tried), dives to the bottom row and zig-zags through the open area before it reaches the goal: a valid route and the longest in moves (20, against 8 and 12). By luck its cost, 20, still beats BFS's 36, which shows that DFS's answer is unpredictable rather than merely bad. IDS gives the same answer as BFS.

### Step 6: compare on the 8-puzzle

The 8-puzzle is harder: the state space has 181,440 reachable states. This start position needs 18 moves.

```python
start = (8, 2, 3,
         5, 0, 6,
         4, 1, 7)
puzzle = EightPuzzle(start)
print(f"{'algorithm':<10} {'moves':>5} {'expanded':>9} {'max frontier':>13}")
for name, search in [("BFS", breadth_first_search), ("UCS", uniform_cost_search),
                     ("IDS", iterative_deepening_search)]:
    r = search(puzzle)
    assert is_valid_solution(puzzle, r.actions)
    print(f"{name:<10} {len(r.actions):>5} {r.expanded:>9,} {r.max_frontier:>13,}")
```

Expected output:

```text
algorithm  moves  expanded  max frontier
BFS           18    17,593         8,840
UCS           18    26,432        11,794
IDS           18    92,699            18
```

All three find an 18-move solution, which is optimal because every move costs 1. UCS does more work than BFS on the same problem because it delays the goal test. IDS expands about five times as many nodes as BFS (the 8-puzzle is far from a uniform tree: many paths reach the same state, and IDS does not remember states between paths), but it never holds more than 18 nodes, against 8,840 for BFS. That trade, time for memory, is why IDS is the default uninformed search for big problems. DFS is left out: with no depth limit it wanders down paths tens of thousands of moves long.

Half of all tile arrangements cannot be solved at all. A move never changes the parity of the number of **inversions** (pairs of tiles in the wrong order, ignoring the blank), so a start whose parity differs from the goal's can never reach it ([Johnson & Story 1879](#references)). Searching from such a start exhausts all 181,440 states of its half before giving up; `is_solvable` answers instantly.

```python
from uninformed_search import is_solvable, inversions

print(inversions(start), is_solvable(start))
swapped = (2, 1, 3, 4, 5, 6, 7, 8, 0)      # goal with tiles 1 and 2 swapped
print(inversions(swapped), is_solvable(swapped))
```

Expected output:

```text
14 True
1 False
```

## Use it

For a graph you can afford to build, networkx has these searches ready-made: `nx.shortest_path` runs BFS when there are no weights and Dijkstra's algorithm (that is, uniform-cost search) when there are. Build the maze as a graph whose edge weight is the cost of entering the target cell, and compare.

```python
import networkx as nx
from uninformed_search import TERRAIN_COST

g = nx.DiGraph()
for r in range(maze.height):
    for c in range(maze.width):
        if maze.cell((r, c)) != "#":
            for a in maze.actions((r, c)):
                t = maze.result((r, c), a)
                g.add_edge((r, c), t, weight=TERRAIN_COST[maze.cell(t)])

steps = nx.shortest_path_length(g, maze.initial, maze.goal)                 # BFS
cost = nx.shortest_path_length(g, maze.initial, maze.goal, weight="weight")  # Dijkstra
print("networkx:", steps, "moves;", cost, "seconds")
print("ours:    ", len(breadth_first_search(maze).actions), "moves;",
      uniform_cost_search(maze).cost, "seconds")
```

Expected output:

```text
networkx: 8 moves; 12 seconds
ours:     8 moves; 12 seconds
```

The tests in [`tests/`](tests/test_uninformed_search.py) repeat this comparison on 150 random mazes. The difference between the two approaches is the reason AI search exists: networkx needs the whole graph in memory first, while our functions generate states only as they reach them, which is the only option for the 10⁴⁰ states of chess.

## Common mistakes

- **Testing the goal too early in UCS.** Stopping when a goal is *generated* returns the first route found, not the cheapest: in the S, A, B example above it returns cost 11 instead of 6. Test when the node is taken out of the priority queue.
- **Forgetting the reached set in BFS.** Without it, BFS on the 8-puzzle re-adds the state it just came from at every step and the frontier grows as bᵈ with b ≈ 3 instead of being bounded by the number of states.
- **Rewarding the wrong thing.** A performance measure on the agent's behaviour ("suck often") rather than on the environment ("floor is clean") gets you an agent that games the measure. The same failure appears in reinforcement learning as reward hacking.
- **Using DFS when you need the best answer.** DFS returns the first route it stumbles on (20 moves above, against 8 or 12). Use BFS, UCS or IDS when optimality matters.
- **Confusing nodes and states.** One state can sit in many nodes (one per route). A reached set keyed on nodes deduplicates nothing.

## Summary

- An agent maps percepts to actions; judge it with a performance measure on the environment, and classify the environment (observable, deterministic, sequential, static, discrete, single-agent) before choosing a method.
- A search problem is: initial state, actions, transition model, goal test, action costs. Solutions are action sequences; optimal ones are cheapest.
- All the algorithms share one loop and differ only in which frontier node comes out next: FIFO gives BFS, lowest g(n) gives UCS, LIFO gives DFS.
- BFS and IDS find the fewest-action solution; UCS finds the cheapest (goal test on removal); DFS finds any solution and uses only O(b·m) memory.
- Iterative deepening gets BFS's answer with DFS's memory for a time overhead of about b/(b − 1).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next: [4.2 Heuristic search and A\*](../02-heuristic-search/README.md) adds knowledge of where the goal lies.

## References

- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapter 2 (intelligent agents) and Chapter 3, Sections 3.1–3.4 (problem-solving by search, uninformed strategies).
- Moore, E. F. (1959). The shortest path through a maze. *Proceedings of the International Symposium on the Theory of Switching*, Part II, 285–292. Harvard University Press.
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numerische Mathematik*, 1, 269–271. https://doi.org/10.1007/BF01386390
- Korf, R. E. (1985). Depth-first iterative-deepening: An optimal admissible tree search. *Artificial Intelligence*, 27(1), 97–109. https://doi.org/10.1016/0004-3702(85)90084-0
- Johnson, W. W., Story, W. E. (1879). Notes on the "15" puzzle. *American Journal of Mathematics*, 2(4), 397–404. https://doi.org/10.2307/2369492
- Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., Narasimhan, K. (2023). Tree of Thoughts: Deliberate problem solving with large language models. *NeurIPS 2023*. https://arxiv.org/abs/2305.10601
- NetworkX documentation, shortest paths. https://networkx.org/documentation/stable/reference/algorithms/shortest_paths.html
