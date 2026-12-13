import random

import networkx as nx
import pytest

from heuristic_search import (
    GOAL_8, TERRAIN_COST, EightPuzzle, GridMaze, astar_search, effective_branching_factor,
    greedy_best_first_search, grid_manhattan, is_solvable, manhattan, misplaced_tiles,
    scramble, uniform_cost_search, weighted_astar_search,
)
from heuristic_search_solutions import (
    ida_star, is_consistent_on, patchy_manhattan, reachable_states, weighted_astar_table,
)

MUD_MAZE = [
    "###################",
    "#.................#",
    "#...#########~~...#",
    "#...........#~~...#",
    "#S..........#~~..G#",
    "#...........#~~...#",
    "#...#########~~...#",
    "#.................#",
    "###################",
]


def replay(problem, actions):
    s, cost = problem.initial, 0
    for a in actions:
        assert a in problem.actions(s)
        t = problem.result(s, a)
        cost += problem.action_cost(s, a, t)
        s = t
    assert problem.is_goal(s)
    return cost


def random_maze(rng, h=8, w=10):
    rows = [["#" if rng.random() < 0.25 else rng.choice("..~") for _ in range(w)] for _ in range(h)]
    (sr, sc), (gr, gc) = rng.sample([(r, c) for r in range(h) for c in range(w)], 2)
    rows[sr][sc], rows[gr][gc] = "S", "G"
    return GridMaze(["".join(r) for r in rows])


def test_mud_maze_numbers():
    m = GridMaze(MUD_MAZE)
    h = grid_manhattan(m)
    ucs, greedy, astar = uniform_cost_search(m), greedy_best_first_search(m, h), astar_search(m, h)
    assert (ucs.cost, greedy.cost, astar.cost) == (22, 38, 22)
    assert astar.expanded < ucs.expanded
    assert replay(m, astar.actions) == 22


def test_astar_matches_networkx_astar_and_dijkstra():
    rng = random.Random(0)
    n = 0
    for _ in range(200):
        m = random_maze(rng)
        g = nx.DiGraph()
        for r in range(m.height):
            for c in range(m.width):
                if m.cell((r, c)) != "#":
                    g.add_node((r, c))
                    for a in m.actions((r, c)):
                        t = m.result((r, c), a)
                        g.add_edge((r, c), t, weight=TERRAIN_COST[m.cell(t)])
        h = grid_manhattan(m)
        ours = astar_search(m, h)
        if not nx.has_path(g, m.initial, m.goal):
            assert ours.node is None
            continue
        n += 1
        ref = nx.astar_path_length(g, m.initial, m.goal,
                                   heuristic=lambda u, v: abs(u[0] - v[0]) + abs(u[1] - v[1]))
        assert ours.cost == ref == nx.dijkstra_path_length(g, m.initial, m.goal)
        assert replay(m, ours.actions) == ours.cost
        assert ours.expanded <= uniform_cost_search(m).expanded
    assert n > 100


def test_heuristic_values():
    s = (8, 2, 3, 5, 0, 6, 4, 1, 7)
    assert misplaced_tiles(GOAL_8) == manhattan(GOAL_8) == 0
    assert misplaced_tiles(s) == 5
    assert manhattan(s) == 10
    # h1 <= h2 <= true cost on random solvable states
    rng = random.Random(1)
    for _ in range(30):
        st = scramble(rng.randint(0, 40), rng)
        assert is_solvable(st)
        c = astar_search(EightPuzzle(st), manhattan).cost
        assert misplaced_tiles(st) <= manhattan(st) <= c


def test_astar_heuristics_agree_and_dominance_saves_work():
    rng = random.Random(2)
    total1 = total2 = 0
    for _ in range(15):
        p = EightPuzzle(scramble(30, rng))
        r0, r1, r2 = uniform_cost_search(p), astar_search(p, misplaced_tiles), astar_search(p, manhattan)
        assert r0.cost == r1.cost == r2.cost
        assert replay(p, r2.actions) == r2.cost
        total1 += r1.expanded
        total2 += r2.expanded
    assert total2 < total1


def test_hardest_puzzle_is_31():
    r = astar_search(EightPuzzle((8, 6, 7, 2, 5, 4, 3, 0, 1)), manhattan)
    assert r.cost == 31


def test_effective_branching_factor():
    # a full binary tree of depth 5 has 1 + 2 + ... + 32 = 63 nodes
    assert effective_branching_factor(62, 5) == pytest.approx(2.0, abs=1e-6)
    assert effective_branching_factor(5, 5) == pytest.approx(1.0, abs=1e-6)
    assert effective_branching_factor(100, 6) == pytest.approx(1.9107, abs=1e-3)
    with pytest.raises(ValueError):
        effective_branching_factor(10, 0)


def test_weighted_astar_bound():
    for start in [(8, 2, 3, 5, 0, 6, 4, 1, 7), (8, 6, 7, 2, 5, 4, 3, 0, 1)]:
        table = weighted_astar_table(start)
        opt = table[0][1]
        for w, cost, _ in table:
            assert opt <= cost <= w * opt


def test_consistency_checks_on_whole_space():
    p = EightPuzzle(GOAL_8)
    states = reachable_states(p)
    assert len(states) == 181_440
    assert is_consistent_on(p, manhattan, states)
    assert is_consistent_on(p, misplaced_tiles, states)
    assert not is_consistent_on(p, patchy_manhattan, states)
    # still admissible, and A* with re-opening stays optimal
    rng = random.Random(3)
    for _ in range(10):
        q = EightPuzzle(scramble(25, rng))
        assert astar_search(q, patchy_manhattan).cost == astar_search(q, manhattan).cost


def test_ida_star():
    for start in [(8, 2, 3, 5, 0, 6, 4, 1, 7), (8, 6, 7, 2, 5, 4, 3, 0, 1), GOAL_8]:
        p = EightPuzzle(start)
        acts, cost, _ = ida_star(p, manhattan)
        assert cost == astar_search(p, manhattan).cost
        assert replay(p, acts) == cost
    m = GridMaze(MUD_MAZE)
    acts, cost, _ = ida_star(m, grid_manhattan(m))
    assert cost == 22
    blocked = GridMaze(["S#G"])
    assert ida_star(blocked, grid_manhattan(blocked))[0] is None
