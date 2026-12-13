# 4.7 Classical planning

> Track: **Deep** · Time: ~90 min · Prerequisites: [4.2 Heuristic search and A*](../02-heuristic-search/README.md), [4.6 Logic and knowledge representation](../06-logic-and-knowledge-representation/README.md)
>
> You will be able to: describe a planning problem in STRIPS, solve it by forward and backward search, explain why goals interact (the Sussman anomaly), build an admissible heuristic by ignoring delete lists, and read a planning graph with its mutual-exclusion links.

**Origin.** STRIPS (the Stanford Research Institute Problem Solver) was designed by Richard Fikes and Nils Nilsson in 1971 to plan the actions of the Shakey robot, and its way of writing an action as preconditions plus an add list and a delete list is still the base of most planning languages ([Fikes & Nilsson 1971](#references)). Gerald Sussman's analysis of why a planner that solves one goal at a time can fail on a three-block problem comes from his work on the HACKER program, published as a book in 1975 ([Sussman 1975](#references)). Avrim Blum and Merrick Furst introduced planning graphs and the Graphplan algorithm in 1995 ([Blum & Furst 1997](#references)); Drew McDermott and colleagues standardised the Planning Domain Definition Language, PDDL, for the 1998 planning competition ([McDermott et al. 1998](#references)).

## Why this matters

A search problem such as the 8-puzzle ([4.2](../02-heuristic-search/README.md)) hands you a state, a list of moves and a goal test. Real problems arrive as a description of the world and of what each action does, and the states are too many to list: three blocks have 22 reachable arrangements once you count the robot hand, ten blocks have tens of millions of arrangements. Planning is the discipline of solving such problems from the *description*, with one general program and no hand-written state graph. It is also an early answer to a question that language-model agents face today: how should an agent order a series of actions so that each one's preconditions hold when it runs? Benchmarks that pose blocks-world problems in words reported that language models of 2023 solved only a minority of them without help ([Valmeekam et al. 2023](#references)), and one line of work has the model write the problem in PDDL and hand it to a classical planner, whose plan is valid for the problem it was given ([Liu et al. 2023](#references)). Knowing how such planners work tells you what that guarantee costs.

## Intuition

A robot hand moves blocks on a table. It can hold one block at a time, and it can pick up a block only if nothing is on top of it. Initially block `c` sits on block `a`, and `b` is alone on the table. The goal: `a` on `b`, and `b` on `c`.

```mermaid
flowchart LR
    subgraph start
      C1["c"] --- A1["a"]
      B1["b"]
    end
    subgraph goal
      A2["a"] --- B2["b"] --- C2["c"]
    end
    start --> goal
```

Try the obvious approach: do one goal at a time. To put `a` on `b`, first lift `c` off `a` and park it on the table, pick up `a`, stack it on `b`. Done with goal one in four moves. Now goal two, `b` on `c`: but `b` is under `a`. You must take `a` off, park it, lift `b`, stack it on `c`, and stack `a` back. Six more moves, ten in total, and the first goal was done and then undone. Starting from scratch, a six-move plan exists: park `c`, put `b` on `c`, put `a` on `b`. The goals *interact*: achieving one in the wrong order destroys progress on the other. This is the Sussman anomaly, and it is why planners search over whole sequences of actions rather than solving goals independently. We will measure both numbers below.

## The idea, precisely

### States and actions

A **state** is the set of facts that are true; every fact not listed is false (the **closed-world assumption**). A fact is a ground atom such as `on(a, b)`. A **STRIPS action** has three sets of facts:

```text
pre(a)   facts that must hold for the action to be applicable
add(a)   facts the action makes true
del(a)   facts the action makes false
```

The action is **applicable** in state s if pre(a) ⊆ s, and then

```text
result(s, a) = (s - del(a)) ∪ add(a)
```

The order matters: first delete, then add, so a fact in both lists ends up true. A **planning problem** is a set of actions, an initial state s₀ and a goal G, a set of facts. A **plan** is a sequence of actions a₁...aₙ, each applicable in the state its predecessor produces, such that G ⊆ the final state. A plan with the fewest actions is **optimal**.

Writing every action by hand is tedious, so we write **action schemas** with variables and instantiate them over the objects (grounding). In PDDL the schema for stacking reads:

```text
(:action stack
  :parameters (?x ?y)
  :precondition (and (holding ?x) (clear ?y))
  :effect (and (on ?x ?y) (clear ?x) (handempty)
               (not (holding ?x)) (not (clear ?y))))
```

With n objects, a schema with k parameters yields about nᵏ ground actions. The number of states is exponential in the number of facts. Deciding whether a propositional STRIPS problem has a plan is PSPACE-complete ([Bylander 1994](#references)), so no planner is fast on every input; the point of the algorithms below is to be fast on the structured problems people actually pose.

### Forward and backward search

**Progression** (forward) search starts at s₀ and applies applicable actions, exactly like the graph search of [4.1](../01-agents-and-uninformed-search/README.md). The state is a full world description, and the branching factor is the number of applicable actions, which can be large when many are irrelevant to the goal.

**Regression** (backward) search starts at the goal and asks which actions could have made it true last. The goal G can be *regressed* through action a if a is **relevant** (add(a) ∩ G ≠ ∅) and **consistent** (del(a) ∩ G = ∅); the new subgoal is

```text
regress(G, a) = (G - add(a)) ∪ pre(a)
```

Search succeeds when a subgoal holds in s₀. Backward search only considers relevant actions, but its nodes are *sets of subgoals*, not states: many different, even contradictory, subgoal sets are reachable, and there is no way to tell that one is impossible without searching it.

### Heuristics from relaxation

A\* needs an admissible estimate of the remaining plan length ([4.2](../02-heuristic-search/README.md)). The standard recipe for planning is to **relax** the problem by ignoring delete lists: an action only ever adds facts. In the relaxed problem, progress is monotone, facts once true stay true, and solving it is easy to do approximately. Define the relaxed cost c(f) of fact f from the current state s:

```text
c(f) = 0                               if f is in s
c(f) = min over actions a adding f of  1 + combine(c(p) for p in pre(a))
```

- **h_max**(s) = max over goal facts g of c(g), with combine = max. It is **admissible**: an action cannot run before its slowest precondition holds, so c(f) never exceeds the true number of actions needed to make f true, and the goal needs at least its hardest fact. But it is weak: it takes the maximum over the goal facts, so it ignores all the work that the other goals need.
- **h_add**(s) = sum over goal facts of c(g), with combine = sum. It counts shared actions several times, so it can overestimate (not admissible), but it separates good states from bad much better.
- **h_FF**(s) is the number of distinct actions in a *relaxed plan* extracted by following, from each goal fact, the action that achieved it cheapest under h_add, down to facts already in s. It is the heuristic of the FF planner ([Hoffmann & Nebel 2001](#references)). The length of the *shortest* relaxed plan, written h⁺, is admissible but NP-hard to compute, which is why FF takes this greedy plan instead ([Bylander 1994](#references)).

The idea of deriving heuristics from a relaxed version of the problem, rather than hand-crafting them as for the 8-puzzle, is what made domain-independent planners practical ([Bonet & Geffner 2001](#references)).

### Planning graphs

A planning graph is a layered structure that over-approximates what is reachable. Layer P₀ holds the facts of s₀. Action layer A₀ holds every action whose preconditions are in P₀ (and not mutually exclusive), plus a **no-op** for every fact that just carries it forward. P₁ holds everything those actions add, and so on. Each layer has at most as many facts and actions as the grounded problem, and the graph levels off within a polynomial number of layers, so it is built in time polynomial in the problem size, unlike the state space.

What makes it informative is **mutual exclusion (mutex)**. Two actions in a layer are mutex if

- **interference**: one deletes a precondition or an add effect of the other, or
- **competing needs**: some precondition of one is mutex with some precondition of the other (in the previous layer).

Two facts in a layer are mutex if *every* pair of actions that could produce them is mutex (and no single action produces both). Mutex facts cannot be true together in any reachable state. The set of facts only grows from layer to layer, and a pair of facts that is not mutex at one layer is not mutex at any later layer, so once the fact set stops growing the mutex count can only fall and the graph **levels off** after finitely many steps.

The first layer where all goal facts appear and no two of them are mutex is a **lower bound** on the number of parallel steps any plan needs; if the graph levels off without that, the goal is unreachable. Graphplan goes further: it searches backward through the graph from that layer to extract a plan, and extends the graph one layer at a time while that fails ([Blum & Furst 1997](#references)). We build the graph and read the bound, which is the part that matters for heuristics.

## Build it

The complete code is in [`src/strips_planning.py`](src/strips_planning.py). Facts are tuples, a state is a `frozenset` of facts, an action is a frozen dataclass of three `frozenset`s.

### Step 1: ground the blocks world

The four schemas are `pickup(x)`, `putdown(x)`, `stack(x, y)` and `unstack(x, y)`. Grounding over three blocks gives 3 + 3 + 6 + 6 = 18 actions.

```python
from strips_planning import (BLOCKS_WORLD, ground, blocks_state, applicable,
                             apply_action, run_plan)

actions = ground(BLOCKS_WORLD, ["a", "b", "c"])
init = blocks_state([["a", "c"], ["b"]])          # towers listed bottom to top
goal = frozenset({("on", "a", "b"), ("on", "b", "c")})

print(len(actions), "ground actions")
print("initial facts:", sorted(init))
print("applicable:", [a.name for a in actions if applicable(init, a)])
unstack_ca = next(a for a in actions if a.name == "unstack(c, a)")
print("after unstack(c, a):", sorted(apply_action(init, unstack_ca)))
```

Expected output:

```text
18 ground actions
initial facts: [('clear', 'b'), ('clear', 'c'), ('handempty',), ('on', 'c', 'a'), ('ontable', 'a'), ('ontable', 'b')]
applicable: ['pickup(b)', 'unstack(c, a)']
after unstack(c, a): [('clear', 'a'), ('clear', 'b'), ('holding', 'c'), ('ontable', 'a'), ('ontable', 'b')]
```

Only two actions apply at the start: the hand can lift `c` (clear, on `a`) or `b` (clear, on the table). After `unstack(c, a)` the hand holds `c`, `a` is clear, and `handempty` is gone.

### Step 2: breadth-first forward search

```python
from strips_planning import bfs_plan

result = bfs_plan(init, goal, actions)
print(len(result.plan), "steps:", result.names)
print("states expanded:", result.expanded)
```

Expected output:

```text
6 steps: ['unstack(c, a)', 'putdown(c)', 'pickup(b)', 'stack(b, c)', 'pickup(a)', 'stack(a, b)']
states expanded: 21
```

Breadth-first search returns a shortest plan, six actions: park `c`, put `b` on `c`, then put `a` on `b`. It looked at 21 states to find it.

### Step 3: why goals interact

Plan for the first goal alone, then for the second while keeping the first:

```python
from strips_planning import run_plan

first = frozenset({("on", "a", "b")})
p1 = bfs_plan(init, first, actions)
mid = run_plan(init, p1.plan)
p2 = bfs_plan(mid, goal, actions)             # now the whole goal, starting from where we are
print("goal 1 alone:", len(p1.plan), "steps:", p1.names)
print("then goal 2 :", len(p2.plan), "steps:", p2.names)
print("total", len(p1.plan) + len(p2.plan), "vs optimal", len(result.plan))
```

Expected output:

```text
goal 1 alone: 4 steps: ['unstack(c, a)', 'putdown(c)', 'pickup(a)', 'stack(a, b)']
then goal 2 : 6 steps: ['unstack(a, b)', 'putdown(a)', 'pickup(b)', 'stack(b, c)', 'pickup(a)', 'stack(a, b)']
total 10 vs optimal 6
```

Solving one goal at a time costs ten moves against six, because the second phase has to dismantle the work of the first. Any method that commits to achieving goals in a fixed order can be fooled this way; search over interleavings does not have to.

### Step 4: heuristics and A*

We compare uninformed and heuristic search on a larger problem: five blocks, two towers, and a goal that forces a new tower in a different order.

```python
from strips_planning import heuristic_plan, make_h_max, make_h_add, make_h_ff

objs = list("abcde")
acts5 = ground(BLOCKS_WORLD, objs)
init5 = blocks_state([["a", "b"], ["c", "d", "e"]])
goal5 = frozenset({("on", "a", "c"), ("on", "c", "e"), ("on", "e", "b"), ("on", "b", "d")})

print("heuristic values at the start of the 3-block problem (true cost 6):")
for name, make in [("h_max", make_h_max), ("h_add", make_h_add), ("h_ff", make_h_ff)]:
    print(f"  {name}: {make(goal, actions)(init):g}")

print()
print(f"{'method':14} {'plan length':>11} {'states expanded':>16}")
r = bfs_plan(init5, goal5, acts5)
print(f"{'breadth-first':14} {len(r.plan):>11} {r.expanded:>16}")
for name, make in [("A* with h_max", make_h_max), ("A* with h_add", make_h_add), ("A* with h_ff", make_h_ff)]:
    r = heuristic_plan(init5, goal5, acts5, make(goal5, acts5))
    print(f"{name:14} {len(r.plan):>11} {r.expanded:>16}")
```

Expected output:

```text
heuristic values at the start of the 3-block problem (true cost 6):
  h_max: 3
  h_add: 5
  h_ff: 5

method         plan length  states expanded
breadth-first           12              783
A* with h_max           12              255
A* with h_add           12               26
A* with h_ff            12               51
```

All four find a 12-step plan. Breadth-first search expands 783 states, A\* with the admissible h_max 255, and the two inadmissible heuristics a few dozen. h_max, being admissible, guarantees an optimal plan; h_add and h_FF carry no such guarantee, and here they happen to return optimal ones too. In practice planners accept that risk and use them in greedy or weighted search ([`heuristic_plan`](src/strips_planning.py) takes a `weight` for that), because they find *a* plan on problems where exact methods run out of memory.

### Step 5: backward search

```python
from strips_planning import regression_plan, regress

stack_ab = next(a for a in actions if a.name == "stack(a, b)")
print("regress", sorted(goal), "through", stack_ab.name)
print("  ->", sorted(regress(goal, stack_ab)))

back = regression_plan(init, goal, actions)
print(len(back.plan), "steps:", back.names)
print("subgoal sets expanded:", back.expanded, "(forward breadth-first expanded", f"{result.expanded})")
```

Expected output:

```text
regress [('on', 'a', 'b'), ('on', 'b', 'c')] through stack(a, b)
  -> [('clear', 'b'), ('holding', 'a'), ('on', 'b', 'c')]
6 steps: ['unstack(c, a)', 'putdown(c)', 'pickup(b)', 'stack(b, c)', 'pickup(a)', 'stack(a, b)']
subgoal sets expanded: 1082 (forward breadth-first expanded 21)
```

Regressing the goal through `stack(a, b)` replaces `on(a, b)` by that action's preconditions, `holding(a)` and `clear(b)`, and keeps `on(b, c)`. The backward search finds a plan of the same length, but expands far more nodes than the forward search did, since nothing tells it that a subgoal such as "holding two blocks" can never hold. Regression shines when the goal is small and the initial state huge, a pattern that is rarer in blocks world than in logistics-style problems.

### Step 6: a planning graph

```python
from strips_planning import build_planning_graph, graph_lower_bound

levels = build_planning_graph(init, actions, goal=goal)
print("level  facts  mutex pairs")
for i, lv in enumerate(levels):
    print(f"{i:5} {len(lv.facts):6} {len(lv.fact_mutex):11}")

holding_c, holding_b = ("holding", "c"), ("holding", "b")
ontable_b = ("ontable", "b")
print("level 1: holding(c) and holding(b) mutex?", frozenset({holding_c, holding_b}) in levels[1].fact_mutex)
print("level 1: holding(c) and ontable(b) mutex?", frozenset({holding_c, ontable_b}) in levels[1].fact_mutex)
print("lower bound on plan length:", graph_lower_bound(init, goal, actions))
```

Expected output:

```text
level  facts  mutex pairs
    0      6           0
    1      9          11
    2     12          24
    3     13          29
    4     16          53
    5     16          49
    6     16          45
level 1: holding(c) and holding(b) mutex? True
level 1: holding(c) and ontable(b) mutex? False
lower bound on plan length: 6
```

At level 1 the facts `holding(c)` and `holding(b)` are mutex: the only action that makes `holding(c)` true is `unstack(c, a)`, the only one for `holding(b)` is `pickup(b)`, and both delete `handempty`, a precondition of the other, so they interfere. But `holding(c)` and `ontable(b)` are not mutex, since `b` can simply stay where it is. Facts never disappear from one level to the next, and a pair of facts that is not mutex stays that way; once the fact set stops growing, the mutex count falls (53, 49, 45 above), as the theory says. The goal `on(a, b)` and `on(b, c)` first appears without a mutex at level 6, and the true optimum is 6: for this problem the bound is exact. It is not always. Graph levels count parallel steps and the graph ignores interactions among three or more facts, so the bound can be loose, but it is cheap and it never overestimates.

## Use it

No planning library is installed here, so the independent check is a generic graph-search library on the *entire* state graph: enumerate all reachable states, connect them by actions, and ask NetworkX for the shortest path to any goal state.

```python
import networkx as nx

def state_graph(init, actions):
    G, frontier = nx.DiGraph(), [init]
    G.add_node(init)
    while frontier:
        s = frontier.pop()
        for a in actions:
            if applicable(s, a):
                t = apply_action(s, a)
                if t not in G:
                    frontier.append(t)
                G.add_edge(s, t)
    return G

for label, i0, g0, acts in [("3 blocks", init, goal, actions), ("5 blocks", init5, goal5, acts5)]:
    G = state_graph(i0, acts)
    dist = nx.single_source_shortest_path_length(G, i0)
    best = min(d for s, d in dist.items() if g0 <= s)
    ours = bfs_plan(i0, g0, acts)
    print(f"{label}: {G.number_of_nodes()} reachable states, "
          f"NetworkX shortest plan {best}, our BFS {len(ours.plan)}, "
          f"A* h_max {len(heuristic_plan(i0, g0, acts, make_h_max(g0, acts)).plan)}")
```

Expected output:

```text
3 blocks: 22 reachable states, NetworkX shortest plan 6, our BFS 6, A* h_max 6
5 blocks: 866 reachable states, NetworkX shortest plan 12, our BFS 12, A* h_max 12
```

All three agree on the optimal length. The point of the comparison is also what it hides: building the whole graph needs every reachable state in memory, 22 for three blocks and 866 for five (arrangements with the hand empty, plus those with one block in the hand), which is nothing for blocks world but impossible for a real domain. Planners search the same graph lazily, guided by a heuristic, and visit a few dozen of those states. For serious use, look at the Fast Downward planner and the PDDL domains of the International Planning Competition; the competition domains are the standard benchmark.

## Common mistakes

- **Forgetting that the delete list is applied before the add list.** If a fact appears in both, it ends up true. Applying them in the other order silently loses facts.
- **Treating missing facts as unknown.** In STRIPS a fact not in the state is false (closed world). A precondition of `clear(x)` is satisfied only if that fact is present; there is no "I do not know".
- **Solving goals one at a time and concatenating the plans.** The Sussman anomaly shows this can fail or waste moves. Check the combined plan by running it, and search for the whole conjunction.
- **Believing h_add or h_FF keep A\* optimal.** Only admissible heuristics (h_max, h⁺) guarantee it. Using an inadmissible one trades optimality for speed; decide on purpose.
- **Reading the planning-graph bound as the plan length.** It is a lower bound on parallel steps, and a plan found later may be longer. Also, a goal whose facts are not mutex in the graph may still be unreachable; non-mutex is necessary, not sufficient.

## Summary

- A STRIPS action has preconditions, an add list and a delete list; `result(s, a) = (s - del) ∪ add`. A plan is an action sequence that reaches a goal state; propositional plan existence is PSPACE-complete.
- Forward search expands full states; backward search regresses goals through relevant, consistent actions and expands sets of subgoals.
- Goals interact: solving them one at a time can undo earlier work (Sussman anomaly: 10 moves instead of 6 on the example).
- Ignoring delete lists gives heuristics: h_max is admissible, h_add and h_FF are more informed but inadmissible. They cut the nodes expanded by an order of magnitude here.
- A planning graph layers facts and actions and records mutex pairs; the first layer with all goals non-mutex is a lower bound on plan length.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next, logic as a rule engine: [4.8 Expert systems and fuzzy logic](../08-expert-systems-and-fuzzy-logic/README.md).

## References

- Fikes, R. E., Nilsson, N. J. (1971). STRIPS: A new approach to the application of theorem proving to problem solving. *Artificial Intelligence*, 2(3-4), 189-208. https://doi.org/10.1016/0004-3702(71)90010-5
- Sussman, G. J. (1975). *A Computer Model of Skill Acquisition*. American Elsevier, New York.
- Bylander, T. (1994). The computational complexity of propositional STRIPS planning. *Artificial Intelligence*, 69(1-2), 165-204. https://doi.org/10.1016/0004-3702(94)90081-7
- Blum, A. L., Furst, M. L. (1997). Fast planning through planning graph analysis. *Artificial Intelligence*, 90(1-2), 281-300. https://doi.org/10.1016/S0004-3702(96)00047-1
- McDermott, D., et al. (1998). PDDL - the Planning Domain Definition Language. Technical report CVC TR-98-003, Yale Center for Computational Vision and Control.
- Bonet, B., Geffner, H. (2001). Planning as heuristic search. *Artificial Intelligence*, 129(1-2), 5-33. https://doi.org/10.1016/S0004-3702(01)00108-4
- Hoffmann, J., Nebel, B. (2001). The FF planning system: fast plan generation through heuristic search. *Journal of Artificial Intelligence Research*, 14, 253-302. https://doi.org/10.1613/jair.855
- Valmeekam, K., Marquez, M., Olmo, A., Sreedharan, S., Kambhampati, S. (2023). PlanBench: an extensible benchmark for evaluating large language models on planning and reasoning about change. *NeurIPS 2023 Datasets and Benchmarks Track*. https://arxiv.org/abs/2206.10498
- Liu, B., Jiang, Y., Zhang, X., Liu, Q., Zhang, S., Biswas, J., Stone, P. (2023). LLM+P: empowering large language models with optimal planning proficiency. https://arxiv.org/abs/2304.11477
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapter 11 (automated planning).
