import random

import networkx as nx
import pytest

from uninformed_search import (
    GOAL_8, EightPuzzle, GridMaze, TERRAIN_COST, breadth_first_search, depth_first_search,
    depth_limited_search, inversions, is_solvable, is_valid_solution, iterative_deepening_search,
    reflex_vacuum_agent, run_vacuum_world, uniform_cost_search,
)
from uninformed_search_solutions import (
    bfs_nodes_generated, bidirectional_bfs_length, eight_puzzle_depth_histogram,
    ids_expansions_formula, ids_expansions_measured, ids_overhead,
)

MAZE = [
    "###########",
    "#S~~~~~~~G#",
    "#.#######.#",
    "#.........#",
    "#.........#",
    "###########",
]


def random_maze(rng: random.Random, h: int = 6, w: int = 7, wall_p: float = 0.25) -> GridMaze:
    rows = [["#" if rng.random() < wall_p else rng.choice(".~.") for _ in range(w)] for _ in range(h)]
    cells = [(r, c) for r in range(h) for c in range(w)]
    s, g = rng.sample(cells, 2)
    rows[s[0]][s[1]] = "S"
    rows[g[0]][g[1]] = "G"
    return GridMaze(["".join(r) for r in rows])


def maze_graph(m: GridMaze) -> nx.DiGraph:
    """The same maze as a networkx graph; edge weight = cost of entering the target cell."""
    g = nx.DiGraph()
    for r in range(m.height):
        for c in range(m.width):
            if m.cell((r, c)) == "#":
                continue
            g.add_node((r, c))
            for a in m.actions((r, c)):
                t = m.result((r, c), a)
                g.add_edge((r, c), t, weight=TERRAIN_COST[m.cell(t)])
    return g


def test_example_maze_numbers():
    m = GridMaze(MAZE)
    bfs, ucs, dfs, ids = (f(m) for f in (breadth_first_search, uniform_cost_search,
                                         depth_first_search, iterative_deepening_search))
    assert (len(bfs.actions), bfs.cost) == (8, 36)
    assert (len(ucs.actions), ucs.cost) == (12, 12)
    assert (len(dfs.actions), dfs.cost) == (20, 20)
    assert (len(ids.actions), ids.cost) == (8, 36)


def test_against_networkx_on_random_mazes():
    rng = random.Random(0)
    checked = 0
    for _ in range(150):
        m = random_maze(rng)
        g = maze_graph(m)
        reachable = nx.has_path(g, m.initial, m.goal)
        results = [f(m) for f in (breadth_first_search, uniform_cost_search,
                                  depth_first_search, iterative_deepening_search)]
        assert all(r.found == reachable for r in results)
        if not reachable:
            continue
        checked += 1
        steps = nx.shortest_path_length(g, m.initial, m.goal)
        cost = nx.dijkstra_path_length(g, m.initial, m.goal)
        bfs, ucs, dfs, ids = results
        assert len(bfs.actions) == steps          # BFS: fewest actions
        assert len(ids.actions) == steps          # IDS: fewest actions too
        assert ucs.cost == cost                   # UCS: cheapest
        assert len(dfs.actions) >= steps          # DFS: some path, maybe long
        for r in results:
            assert is_valid_solution(m, r.actions)
    assert checked > 50


def test_eight_puzzle_solvability_and_optimality():
    assert inversions(GOAL_8) == 0
    assert is_solvable((8, 2, 3, 5, 0, 6, 4, 1, 7))
    assert not is_solvable((2, 1, 3, 4, 5, 6, 7, 8, 0))  # one swap: odd parity
    start = (8, 2, 3, 5, 0, 6, 4, 1, 7)
    p = EightPuzzle(start)
    bfs, ucs, ids = breadth_first_search(p), uniform_cost_search(p), iterative_deepening_search(p)
    assert len(bfs.actions) == len(ucs.actions) == len(ids.actions) == 18
    assert all(is_valid_solution(p, r.actions) for r in (bfs, ucs, ids))
    assert ids.max_frontier < 50 < bfs.max_frontier  # IDS's memory is tiny


def test_unsolvable_puzzle_search_exhausts_half_the_space():
    r = breadth_first_search(EightPuzzle((2, 1, 3, 4, 5, 6, 7, 8, 0)))
    assert not r.found
    assert r.expanded == 181_440  # every state in the start's half of the space


def test_depth_limited_cutoff_flag():
    m = GridMaze(MAZE)
    r = depth_limited_search(m, 3)
    assert not r.found and r.cutoff
    assert depth_limited_search(m, 8).found


def test_start_is_goal():
    p = EightPuzzle(GOAL_8)
    for f in (breadth_first_search, uniform_cost_search, depth_first_search, iterative_deepening_search):
        r = f(p)
        assert r.found and r.actions == []


def test_bad_inputs():
    with pytest.raises(ValueError):
        GridMaze(["S..", "..G", "."])
    with pytest.raises(ValueError):
        GridMaze(["S..", "..."])
    with pytest.raises(ValueError):
        EightPuzzle((1, 2, 3))


def test_vacuum_agent():
    trace, score = run_vacuum_world(reflex_vacuum_agent, {"A": True, "B": True})
    assert [a for _, a in trace] == ["Suck", "Right", "Suck", "Left"]
    assert score == 1 + 1 + 2 + 2


def test_exercise_counts():
    assert bfs_nodes_generated(10, 5) == 111_110
    for b, d in [(2, 6), (3, 5), (4, 3)]:
        assert ids_expansions_measured(b, d) == ids_expansions_formula(b, d)
    assert ids_overhead(10, 8) == pytest.approx(10 / 9, rel=1e-3)


def test_bidirectional_matches_bfs():
    rng = random.Random(1)
    for _ in range(100):
        m = random_maze(rng)
        r = breadth_first_search(m)
        expected = len(r.actions) if r.found else None
        assert bidirectional_bfs_length(m, m.goal) == expected
    start = (8, 2, 3, 5, 0, 6, 4, 1, 7)
    assert bidirectional_bfs_length(EightPuzzle(start), GOAL_8) == 18


def test_eight_puzzle_space():
    h = eight_puzzle_depth_histogram()
    assert sum(h.values()) == 181_440
    assert max(h) == 31 and h[31] == 2
    assert h[0] == 1 and h[1] == 2
