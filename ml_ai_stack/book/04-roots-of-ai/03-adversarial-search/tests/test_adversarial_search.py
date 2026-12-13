import itertools
import random

import pytest

from adversarial_search import (
    Counter, TicTacToe, TreeGame, alphabeta_value, best_move, can_lose_against_anyone,
    center_corners_first, depth_limited_alphabeta, minimax_value, open_lines_eval,
    perfect_player, play, random_player, random_tree,
)
from adversarial_search_solutions import (
    canonical, count_games_and_positions, hand_tree_answer, knuth_moore_leaves,
    leaves_evaluated, memo_minimax_calls, nim_first_player_wins, nim_value_by_search,
    perfectly_ordered, positions_up_to_symmetry,
)

G = TicTacToe()


def test_rules():
    assert G.winner("XXX" "OO." "...") == "X"
    assert G.winner("XO." "XO." ".O.") == "O"
    assert G.winner("X.." ".X." "..X") == "X"
    assert G.is_terminal("XOX" "XOO" "OXX") and G.utility("XOX" "XOO" "OXX") == 0
    assert G.actions("XXX" "OO." "...") == []          # game over: no moves
    assert G.to_move("X........") == "O"
    with pytest.raises(ValueError):
        G.result("X........", 0)


def test_empty_board_is_a_draw_and_node_counts():
    c_mm, c_ab = Counter(), Counter()
    assert minimax_value(G, G.initial, c_mm) == 0
    assert alphabeta_value(G, G.initial, counter=c_ab) == 0
    assert c_mm.nodes == 549_946
    assert c_ab.nodes == 18_297 < c_mm.nodes


def test_alphabeta_equals_minimax_on_many_positions():
    rng = random.Random(0)
    for _ in range(300):
        s = G.initial
        for _ in range(rng.randint(0, 6)):
            if G.is_terminal(s):
                break
            s = G.result(s, rng.choice(G.actions(s)))
        c1, c2 = Counter(), Counter()
        assert alphabeta_value(G, s, counter=c2) == minimax_value(G, s, c1)
        assert c2.nodes <= c1.nodes
        assert alphabeta_value(G, s, order=center_corners_first) == minimax_value(G, s)


def test_alphabeta_window_semantics():
    # The result is exact inside the window and a correct-side bound outside it.
    rng = random.Random(1)
    for _ in range(200):
        tree = random_tree(3, 3, rng)
        v = minimax_value(TreeGame(tree), ())
        for lo, hi in [(-1, 2), (0.2, 0.8), (0.0, 0.3), (0.6, 1.0)]:
            r = alphabeta_value(TreeGame(tree), (), lo, hi)
            if lo < v < hi:
                assert r == v
            elif v <= lo:
                assert r <= lo
            else:
                assert r >= hi


def test_alphabeta_on_random_trees():
    rng = random.Random(2)
    for b, d in itertools.product([2, 3, 4], [1, 2, 3, 4, 5]):
        tree = random_tree(b, d, rng)
        assert alphabeta_value(TreeGame(tree), ()) == minimax_value(TreeGame(tree), ())
        assert leaves_evaluated(tree) <= b ** d


def test_perfect_player_never_loses_against_any_opponent():
    assert not can_lose_against_anyone(G, G.initial, "X")
    assert not can_lose_against_anyone(G, G.initial, "O")


def test_matches():
    rng = random.Random(3)
    assert play(G, perfect_player, perfect_player, rng) == 0
    results = [play(G, perfect_player, random_player, rng) for _ in range(30)]
    results += [-play(G, random_player, perfect_player, rng) for _ in range(30)]
    assert min(results) >= 0


def test_best_move_takes_a_win_and_blocks():
    assert best_move(G, "XX." "OO." "...") == 2           # X wins at once
    assert best_move(G, "XX." ".O." "...") == 2           # O must block
    assert best_move(G, "XX." ".O." "...", order=center_corners_first) == 2


def test_depth_limited_search():
    assert open_lines_eval(G.initial) == 0
    assert open_lines_eval("....X....") == pytest.approx(4 / 9)
    # a full-depth search equals minimax; shallow searches visit far fewer nodes
    c = Counter()
    assert depth_limited_alphabeta(G, G.initial, 9, open_lines_eval, counter=c) == 0
    c2 = Counter()
    depth_limited_alphabeta(G, G.initial, 2, open_lines_eval, counter=c2)
    assert c2.nodes < 100 < c.nodes


def test_exercise_answers():
    assert hand_tree_answer() == (3, [3, 5, 9, 2, 1])
    assert count_games_and_positions() == (255_168, 5_478, 958)
    assert positions_up_to_symmetry() == 765
    assert memo_minimax_calls() == (0, 765)
    assert canonical("X........") == canonical("........X")


def test_knuth_moore_best_case():
    rng = random.Random(4)
    for b, d in [(2, 3), (2, 6), (3, 4), (4, 5), (5, 3)]:
        tree = random_tree(b, d, rng)
        _, ordered = perfectly_ordered(tree)
        assert leaves_evaluated(ordered) == knuth_moore_leaves(b, d)


def test_nim_matches_bouton():
    for heaps in itertools.product(range(0, 4), repeat=3):
        heaps = [h for h in heaps if h]
        if not heaps:
            continue
        assert (nim_value_by_search(heaps) == 1) == nim_first_player_wins(heaps)
