import itertools
import random

import networkx as nx
import pytest

from planning_solutions import (goal_count, goal_count_counterexample,
                                impossible_goal_report, is_valid_plan,
                                solve_delivery)
from strips_planning import (BLOCKS_WORLD, Action, applicable, apply_action,
                             bfs_plan, blocks_state, build_planning_graph,
                             graph_lower_bound, ground, heuristic_plan,
                             make_h_add, make_h_ff, make_h_max, regress,
                             regression_plan, relaxed_costs, run_plan)

OBJS3 = ["a", "b", "c"]
ACTIONS3 = ground(BLOCKS_WORLD, OBJS3)
INIT = blocks_state([["a", "c"], ["b"]])
GOAL = frozenset({("on", "a", "b"), ("on", "b", "c")})


def reachable_graph(init, actions):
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


def test_action_semantics_delete_then_add():
    a = Action("x", frozenset({"p"}), frozenset({"q", "p"}), frozenset({"p"}))
    assert apply_action(frozenset({"p"}), a) == frozenset({"p", "q"})


def test_grounding_counts():
    assert len(ground(BLOCKS_WORLD, OBJS3)) == 3 + 3 + 6 + 6
    assert len(ground(BLOCKS_WORLD, list("abcde"))) == 5 + 5 + 20 + 20


def test_blocks_state_encoding():
    s = blocks_state([["a", "c"], ["b"]])
    assert s == frozenset({("handempty",), ("ontable", "a"), ("on", "c", "a"),
                           ("clear", "c"), ("ontable", "b"), ("clear", "b")})


def test_sussman_optimal_length_and_validity():
    r = bfs_plan(INIT, GOAL, ACTIONS3)
    assert len(r.plan) == 6
    assert is_valid_plan(INIT, GOAL, r.plan)
    swapped = [r.plan[1], r.plan[0]] + r.plan[2:]
    assert not is_valid_plan(INIT, GOAL, swapped)


def test_bfs_matches_networkx_on_random_problems():
    rng = random.Random(0)
    actions = ground(BLOCKS_WORLD, list("abcd"))
    for _ in range(8):
        blocks = list("abcd")
        rng.shuffle(blocks)
        cuts = sorted(rng.sample(range(1, 4), rng.randint(0, 2)))
        towers = [blocks[i:j] for i, j in zip([0] + cuts, cuts + [4])]
        init = blocks_state(towers)
        rng.shuffle(blocks)
        goal = frozenset(("on", blocks[i], blocks[i + 1]) for i in range(rng.randint(1, 3)))
        G = reachable_graph(init, actions)
        dist = nx.single_source_shortest_path_length(G, init)
        best = min((d for s, d in dist.items() if goal <= s), default=None)
        r = bfs_plan(init, goal, actions)
        assert (None if r.plan is None else len(r.plan)) == best


def test_unreachable_state_count():
    assert reachable_graph(INIT, ACTIONS3).number_of_nodes() == 22


def test_hmax_is_admissible_and_astar_optimal():
    actions = ground(BLOCKS_WORLD, list("abcd"))
    G = reachable_graph(blocks_state([list("abcd")]), actions)
    goal = frozenset({("on", "a", "b"), ("on", "b", "c"), ("on", "c", "d")})
    h = make_h_max(goal, actions)
    # true cost to goal for each state: reverse BFS over the goal states
    goals = [s for s in G if goal <= s]
    H = G.reverse(copy=False)
    dist = {}
    for g in goals:
        for s, d in nx.single_source_shortest_path_length(H, g).items():
            dist[s] = min(dist.get(s, 1e9), d)
    for s in G:
        assert h(s) <= dist.get(s, float("inf"))
    init = blocks_state([list("abcd")])
    assert len(heuristic_plan(init, goal, actions, h).plan) == dist[init]


def test_heuristics_zero_on_goal_and_consistent_values():
    for make in (make_h_max, make_h_add, make_h_ff):
        h = make(GOAL, ACTIONS3)
        goal_state = run_plan(INIT, bfs_plan(INIT, GOAL, ACTIONS3).plan)
        assert h(goal_state) == 0
        assert h(INIT) > 0
    assert make_h_max(GOAL, ACTIONS3)(INIT) <= make_h_add(GOAL, ACTIONS3)(INIT)


def test_h_add_overestimates_somewhere():
    # one action (stack) achieves both goal facts, h_add counts them separately
    state, goal, _, _ = goal_count_counterexample()
    actions = ground(BLOCKS_WORLD, ["a", "b"])
    assert make_h_add(goal, actions)(state) == 2
    assert len(bfs_plan(state, goal, actions).plan) == 1


def test_unreachable_goal_has_infinite_heuristic():
    actions = ground(BLOCKS_WORLD, OBJS3)
    goal = frozenset({("on", "a", "a")})
    assert make_h_max(goal, actions)(INIT) == float("inf")


def test_regress():
    stack_ab = next(a for a in ACTIONS3 if a.name == "stack(a, b)")
    g = frozenset({("on", "a", "b"), ("handempty",)})
    assert regress(g, stack_ab) == frozenset({("holding", "a"), ("clear", "b")})
    unstack_ab = next(a for a in ACTIONS3 if a.name == "unstack(a, b)")
    pickup_a = next(a for a in ACTIONS3 if a.name == "pickup(a)")
    assert regress(g, unstack_ab) is None and regress(g, pickup_a) is None


def test_regression_plan_valid_and_optimal():
    r = regression_plan(INIT, GOAL, ACTIONS3)
    assert is_valid_plan(INIT, GOAL, r.plan)
    assert len(r.plan) == len(bfs_plan(INIT, GOAL, ACTIONS3).plan)


def test_planning_graph_monotonic_and_bound():
    levels = build_planning_graph(INIT, ACTIONS3, goal=GOAL)
    for prev, nxt in zip(levels, levels[1:]):
        assert prev.facts <= nxt.facts
    # persistent mutex pairs only disappear: a non-mutex pair stays non-mutex
    for prev, nxt in zip(levels, levels[1:]):
        for p, q in itertools.combinations(sorted(prev.facts), 2):
            if frozenset((p, q)) not in prev.fact_mutex:
                assert frozenset((p, q)) not in nxt.fact_mutex
    assert graph_lower_bound(INIT, GOAL, ACTIONS3) <= len(bfs_plan(INIT, GOAL, ACTIONS3).plan)


def test_planning_graph_bound_never_exceeds_optimal_on_random_problems():
    rng = random.Random(1)
    actions = ground(BLOCKS_WORLD, list("abcd"))
    for _ in range(6):
        blocks = list("abcd")
        rng.shuffle(blocks)
        init = blocks_state([blocks[:2], blocks[2:]])
        rng.shuffle(blocks)
        goal = frozenset(("on", blocks[i], blocks[i + 1]) for i in range(3))
        opt = bfs_plan(init, goal, actions).plan
        assert len(opt) >= graph_lower_bound(init, goal, actions)


def test_mutex_facts():
    levels = build_planning_graph(INIT, ACTIONS3, goal=GOAL)
    assert frozenset({("holding", "c"), ("holding", "b")}) in levels[1].fact_mutex
    assert frozenset({("holding", "c"), ("ontable", "b")}) not in levels[1].fact_mutex


# ---- exercise solutions ----

def test_exercise_delivery():
    r, init, goal = solve_delivery()
    assert len(r.plan) == 7
    assert is_valid_plan(init, goal, r.plan)


def test_exercise_goal_count_overestimates():
    state, goal, h, true_cost = goal_count_counterexample()
    assert goal_count(state, goal) == h == 2 and true_cost == 1


def test_exercise_impossible_goal():
    bound, depth, plan, expanded = impossible_goal_report()
    assert bound is None and plan is None and expanded == 22
    assert depth <= 10


def test_relaxed_costs_basic():
    cost, _ = relaxed_costs(INIT, ACTIONS3, max)
    assert cost[("handempty",)] == 0
    assert cost[("holding", "c")] == 1
    assert cost[("on", "b", "c")] == 2
