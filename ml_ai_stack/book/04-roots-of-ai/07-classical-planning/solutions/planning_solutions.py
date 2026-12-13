"""Reference solutions for the chapter 4.7 exercises.

Exercise 2 (regression by hand). Goal G = {on(a,b), handempty}.
  stack(a,b):   adds on(a,b) and handempty, deletes holding(a) and clear(b),
                neither in G, so it is relevant and consistent. Regressed goal:
                (G - add) | pre = {holding(a), clear(b)}.
  unstack(a,b): adds holding(a) and clear(b); nothing in G, so it is irrelevant
                (it also deletes on(a,b) and handempty, so it is inconsistent).
  pickup(a):    adds holding(a) only: irrelevant; it also deletes handempty.

Exercise 4 (goal counting is not admissible). Let h = number of goal facts that
are false in the state. From a state where the hand holds `a` and `b` is clear,
with goal {on(a,b), handempty}, h = 2, but the single action stack(a,b)
achieves both facts, so the true cost is 1 and h overestimates.

Exercise 5 (why mutex helps). The goal {on(a,b), on(b,a)} is impossible: on(a,b)
can only be added by stack(a,b), which needs holding(a); on(b,a) only by
stack(b,a), which needs holding(b); holding(a) and holding(b) are mutex because
the hand holds one block. The planning graph discovers this in a few layers
without exploring any state; breadth-first search has to exhaust all 22 states.
"""
from __future__ import annotations

from strips_planning import (Action, Schema, bfs_plan, build_planning_graph,
                             blocks_state, ground, graph_lower_bound, run_plan,
                             BLOCKS_WORLD)


def is_valid_plan(init, goal, plan: list[Action]) -> bool:
    """True if every action is applicable in turn and the goal holds at the end."""
    try:
        return goal <= run_plan(init, plan)
    except ValueError:
        return False


def delivery_schemas() -> list[Schema]:
    """A robot with one hand moves between rooms and carries boxes."""
    return [
        Schema("move", ("?from", "?to"),
               pre=(("robot_at", "?from"),),
               add=(("robot_at", "?to"),),
               delete=(("robot_at", "?from"),)),
        Schema("grab", ("?b", "?r"),
               pre=(("robot_at", "?r"), ("box_at", "?b", "?r"), ("handfree",)),
               add=(("holding", "?b"),),
               delete=(("box_at", "?b", "?r"), ("handfree",))),
        Schema("drop", ("?b", "?r"),
               pre=(("robot_at", "?r"), ("holding", "?b")),
               add=(("box_at", "?b", "?r"), ("handfree",)),
               delete=(("holding", "?b"),)),
    ]


def solve_delivery():
    """Two boxes in room1, robot in room1, goal: both boxes in room2."""
    actions = ground(delivery_schemas(), ["room1", "room2", "box1", "box2"])
    init = frozenset({("robot_at", "room1"), ("box_at", "box1", "room1"),
                      ("box_at", "box2", "room1"), ("handfree",)})
    goal = frozenset({("box_at", "box1", "room2"), ("box_at", "box2", "room2")})
    return bfs_plan(init, goal, actions), init, goal


def goal_count(state, goal) -> int:
    return len(goal - state)


def goal_count_counterexample():
    """(state, goal, h value, true cost) where goal counting overestimates."""
    actions = ground(BLOCKS_WORLD, ["a", "b"])
    state = frozenset({("holding", "a"), ("clear", "b"), ("ontable", "b")})
    goal = frozenset({("on", "a", "b"), ("handempty",)})
    true_cost = len(bfs_plan(state, goal, actions).plan)
    return state, goal, goal_count(state, goal), true_cost


def impossible_goal_report():
    """Planning graph verdict and the states breadth-first search had to expand."""
    actions = ground(BLOCKS_WORLD, ["a", "b", "c"])
    init = blocks_state([["a", "c"], ["b"]])
    goal = frozenset({("on", "a", "b"), ("on", "b", "a")})
    levels = build_planning_graph(init, actions, goal=goal)
    search = bfs_plan(init, goal, actions)
    return graph_lower_bound(init, goal, actions), len(levels) - 1, search.plan, search.expanded
