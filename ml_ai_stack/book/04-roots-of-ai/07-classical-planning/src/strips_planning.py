"""Classical planning with STRIPS actions: grounding, forward and backward search,
delete-relaxation heuristics and planning-graph expansion.

A fact is a tuple such as ("on", "a", "b"). A state is a frozenset of facts (the
facts that are true; everything else is false). A STRIPS action has a
precondition set, an add list and a delete list. Applying an action to a state s
whose preconditions hold gives (s - delete) | add.
"""
from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass
from typing import Callable

Fact = tuple
State = frozenset


@dataclass(frozen=True)
class Action:
    name: str
    pre: frozenset
    add: frozenset
    delete: frozenset


@dataclass(frozen=True)
class Schema:
    """An action with variables (strings starting with '?') in its fact templates."""
    name: str
    params: tuple
    pre: tuple
    add: tuple
    delete: tuple


def ground(schemas: list[Schema], objects: list[str]) -> list[Action]:
    """Instantiate every schema with every assignment of distinct objects to its parameters."""
    actions = []
    for sc in schemas:
        for combo in itertools.permutations(objects, len(sc.params)):
            sub = dict(zip(sc.params, combo))

            def inst(templates):
                return frozenset(tuple(sub.get(t, t) for t in f) for f in templates)

            actions.append(Action(f"{sc.name}({', '.join(combo)})",
                                  inst(sc.pre), inst(sc.add), inst(sc.delete)))
    return actions


def applicable(state: State, action: Action) -> bool:
    return action.pre <= state


def apply_action(state: State, action: Action) -> State:
    return (state - action.delete) | action.add


def run_plan(state: State, plan: list[Action]) -> State:
    """Execute a plan, raising ValueError if some precondition fails."""
    for a in plan:
        if not applicable(state, a):
            raise ValueError(f"{a.name} is not applicable")
        state = apply_action(state, a)
    return state


# ---------------------------------------------------------------------------
# Blocks world
# ---------------------------------------------------------------------------

BLOCKS_WORLD = [
    Schema("pickup", ("?x",),
           pre=(("clear", "?x"), ("ontable", "?x"), ("handempty",)),
           add=(("holding", "?x"),),
           delete=(("clear", "?x"), ("ontable", "?x"), ("handempty",))),
    Schema("putdown", ("?x",),
           pre=(("holding", "?x"),),
           add=(("clear", "?x"), ("ontable", "?x"), ("handempty",)),
           delete=(("holding", "?x"),)),
    Schema("stack", ("?x", "?y"),
           pre=(("holding", "?x"), ("clear", "?y")),
           add=(("on", "?x", "?y"), ("clear", "?x"), ("handempty",)),
           delete=(("holding", "?x"), ("clear", "?y"))),
    Schema("unstack", ("?x", "?y"),
           pre=(("on", "?x", "?y"), ("clear", "?x"), ("handempty",)),
           add=(("holding", "?x"), ("clear", "?y")),
           delete=(("on", "?x", "?y"), ("clear", "?x"), ("handempty",))),
]


def blocks_state(towers: list[list[str]]) -> State:
    """State from towers listed bottom to top, e.g. [["a", "b"], ["c"]]."""
    facts = {("handempty",)}
    for tower in towers:
        facts.add(("ontable", tower[0]))
        for lower, upper in zip(tower, tower[1:]):
            facts.add(("on", upper, lower))
        facts.add(("clear", tower[-1]))
    return frozenset(facts)


# ---------------------------------------------------------------------------
# Forward (progression) search
# ---------------------------------------------------------------------------

@dataclass
class PlanResult:
    plan: list[Action] | None
    expanded: int

    @property
    def names(self) -> list[str] | None:
        return None if self.plan is None else [a.name for a in self.plan]


def _extract(parent: dict, state: State) -> list[Action]:
    plan = []
    while parent[state] is not None:
        state, action = parent[state]
        plan.append(action)
    return plan[::-1]


def bfs_plan(init: State, goal: frozenset, actions: list[Action]) -> PlanResult:
    """Breadth-first forward search: a shortest plan, if one exists."""
    parent: dict = {init: None}
    frontier, expanded = deque([init]), 0
    while frontier:
        s = frontier.popleft()
        if goal <= s:
            return PlanResult(_extract(parent, s), expanded)
        expanded += 1
        for a in actions:
            if applicable(s, a):
                t = apply_action(s, a)
                if t not in parent:
                    parent[t] = (s, a)
                    frontier.append(t)
    return PlanResult(None, expanded)


def heuristic_plan(init: State, goal: frozenset, actions: list[Action],
                   h: Callable[[State], float], weight: float = 1.0) -> PlanResult:
    """Best-first search ordered by g + weight * h(state).

    weight = 1 is A* (optimal if h is admissible); a large weight approaches
    greedy best-first search (fast, no optimality guarantee).
    """
    tie = itertools.count()
    best_g = {init: 0}
    parent: dict = {init: None}
    frontier = [(weight * h(init), next(tie), 0, init)]
    closed, expanded = set(), 0
    while frontier:
        _, _, g, s = heapq.heappop(frontier)
        if s in closed:
            continue
        if goal <= s:
            return PlanResult(_extract(parent, s), expanded)
        closed.add(s)
        expanded += 1
        for a in actions:
            if applicable(s, a):
                t = apply_action(s, a)
                if g + 1 < best_g.get(t, float("inf")):
                    best_g[t] = g + 1
                    parent[t] = (s, a)
                    hv = h(t)
                    if hv < float("inf"):
                        heapq.heappush(frontier, (g + 1 + weight * hv, next(tie), g + 1, t))
    return PlanResult(None, expanded)


# ---------------------------------------------------------------------------
# Delete-relaxation heuristics
# ---------------------------------------------------------------------------

def relaxed_costs(state: State, actions: list[Action], combine: Callable) -> tuple[dict, dict]:
    """Cost of reaching each fact when delete lists are ignored (Bellman-Ford style).

    cost(fact in state) = 0. An action's cost is 1 + combine(costs of its
    preconditions); each fact it adds gets the minimum over its achievers.
    `combine` is max (h_max) or sum (h_add). Also returns the best supporter of
    each fact, used to extract a relaxed plan.
    """
    cost = {f: 0 for f in state}
    supporter: dict = {}
    changed = True
    while changed:
        changed = False
        for a in actions:
            if all(p in cost for p in a.pre):
                costs = [cost[p] for p in a.pre]
                c = 1 + (combine(costs) if costs else 0)
                for f in a.add:
                    if c < cost.get(f, float("inf")):
                        cost[f] = c
                        supporter[f] = a
                        changed = True
    return cost, supporter


def make_h_max(goal: frozenset, actions: list[Action]) -> Callable[[State], float]:
    """h_max: the cost of the most expensive goal fact in the relaxed problem. Admissible."""
    def h(state: State) -> float:
        cost, _ = relaxed_costs(state, actions, max)
        return max([cost.get(g, float("inf")) for g in goal], default=0)
    return h


def make_h_add(goal: frozenset, actions: list[Action]) -> Callable[[State], float]:
    """h_add: the sum of the goal facts' relaxed costs. Informative, not admissible."""
    def h(state: State) -> float:
        cost, _ = relaxed_costs(state, actions, sum)
        return sum(cost.get(g, float("inf")) for g in goal)
    return h


def make_h_ff(goal: frozenset, actions: list[Action]) -> Callable[[State], float]:
    """h_FF: the number of actions in a relaxed plan extracted with best supporters."""
    def h(state: State) -> float:
        cost, supporter = relaxed_costs(state, actions, sum)
        if any(g not in cost for g in goal):
            return float("inf")
        chosen, stack, seen = set(), list(goal), set()
        while stack:
            f = stack.pop()
            if f in state or f in seen:
                continue
            seen.add(f)
            a = supporter[f]
            chosen.add(a)
            stack.extend(a.pre)
        return len(chosen)
    return h


# ---------------------------------------------------------------------------
# Backward (regression) search
# ---------------------------------------------------------------------------

def regress(goal: frozenset, action: Action) -> frozenset | None:
    """The goal that must hold *before* `action` so that `goal` holds after it.

    None if the action is irrelevant (adds nothing the goal needs) or harmful
    (deletes something the goal needs).
    """
    if not (action.add & goal) or (action.delete & goal):
        return None
    return (goal - action.add) | action.pre


def regression_plan(init: State, goal: frozenset, actions: list[Action]) -> PlanResult:
    """Breadth-first search backward from the goal; a state is a set of subgoals."""
    parent: dict = {goal: None}
    frontier, expanded = deque([goal]), 0
    while frontier:
        g = frontier.popleft()
        if g <= init:
            plan = []                     # parents point forward in time, so no reversal
            while parent[g] is not None:
                g, a = parent[g]
                plan.append(a)
            return PlanResult(plan, expanded)
        expanded += 1
        for a in actions:
            r = regress(g, a)
            if r is not None and r not in parent:
                parent[r] = (g, a)
                frontier.append(r)
    return PlanResult(None, expanded)


# ---------------------------------------------------------------------------
# Planning graph (Blum & Furst 1997): expansion with mutual exclusion
# ---------------------------------------------------------------------------

def _noop(f: Fact) -> Action:
    return Action(f"noop{f}", frozenset([f]), frozenset([f]), frozenset())


@dataclass
class GraphLevel:
    facts: frozenset
    fact_mutex: frozenset          # frozenset of frozenset({p, q}) pairs
    actions: frozenset = frozenset()
    action_mutex: frozenset = frozenset()


def _actions_interfere(a: Action, b: Action) -> bool:
    return bool(a.delete & (b.pre | b.add)) or bool(b.delete & (a.pre | a.add))


def build_planning_graph(init: State, actions: list[Action], max_levels: int = 50,
                         goal: frozenset | None = None) -> list[GraphLevel]:
    """Alternate fact levels and action levels, tracking mutex pairs.

    Level 0 holds the initial facts. Expansion stops when every goal fact is
    present and no two are mutex (if `goal` is given), or when the graph levels
    off (two consecutive fact levels identical, including mutexes).
    """
    levels = [GraphLevel(init, frozenset())]
    while len(levels) <= max_levels:
        prev = levels[-1]
        if goal is not None and goal <= prev.facts and not any(
                frozenset(p) in prev.fact_mutex for p in itertools.combinations(goal, 2)):
            break
        candidates = [a for a in actions if a.pre <= prev.facts and not any(
            frozenset(p) in prev.fact_mutex for p in itertools.combinations(a.pre, 2))]
        candidates += [_noop(f) for f in sorted(prev.facts)]
        a_mutex = {frozenset((a, b)) for a, b in itertools.combinations(candidates, 2)
                   if _actions_interfere(a, b) or any(
                       frozenset((p, q)) in prev.fact_mutex for p in a.pre for q in b.pre)}
        achievers: dict = {}
        for a in candidates:
            for f in a.add:
                achievers.setdefault(f, []).append(a)
        facts = frozenset(achievers)
        f_mutex = set()
        for p, q in itertools.combinations(sorted(facts), 2):
            if all(a is not b and frozenset((a, b)) in a_mutex
                   for a in achievers[p] for b in achievers[q]):
                f_mutex.add(frozenset((p, q)))
        prev.actions, prev.action_mutex = frozenset(candidates), frozenset(a_mutex)
        nxt = GraphLevel(facts, frozenset(f_mutex))
        if nxt.facts == prev.facts and nxt.fact_mutex == prev.fact_mutex:
            levels.append(nxt)
            break                                       # levelled off
        levels.append(nxt)
    return levels


def graph_lower_bound(init: State, goal: frozenset, actions: list[Action]) -> int | None:
    """First level at which all goal facts appear with no mutex pair among them.

    No plan can be shorter (counting parallel steps as one) than this level; None
    means the goal is unreachable.
    """
    levels = build_planning_graph(init, actions, goal=goal)
    last = levels[-1]
    ok = goal <= last.facts and not any(
        frozenset(p) in last.fact_mutex for p in itertools.combinations(goal, 2))
    return len(levels) - 1 if ok else None
