import math
import random

import pytest

from mcts_uct import (
    TicTacToe, make_mcts_player, mcts, mcts_move, optimal_moves, perfect_player, play,
    random_player, root_table, run_ucb1, ttt_value, ucb1_score,
)
from mcts_uct_solutions import (
    Nim, best_arm_share, exploration_sweep, hand_scores, nim_winning_moves, noisy_value,
    perfect_value, puct_move, puct_search, uniform_prior,
)

G = TicTacToe()
TRAP = "X...O...X"


def test_exact_solver():
    assert ttt_value(G.initial) == 0
    assert optimal_moves(TRAP) == [1, 3, 5, 7]
    assert optimal_moves("XX.OO....") == [2]


def test_ucb1_score():
    assert ucb1_score(0.5, 0, 10) == math.inf
    assert ucb1_score(0.6, 10, 20) == pytest.approx(0.6 + math.sqrt(2 * math.log(20) / 10))
    s = hand_scores()
    assert s["C"] > s["A"] > s["B"]
    assert s["A"] == pytest.approx(1.374, abs=1e-3)


def test_ucb1_concentrates_on_best_arm():
    shares = [best_arm_share([0.2, 0.5, 0.6], T, 0) for T in (100, 1000, 10000)]
    assert shares[0] < shares[1] < shares[2]
    assert shares[2] > 0.85
    pulls, _ = run_ucb1([0.1, 0.9], 500, random.Random(1))
    assert sum(pulls) == 500 and pulls[1] > 400


def test_tree_statistics_are_consistent():
    root = mcts(G, G.initial, 500, random.Random(0))
    assert root.visits == 500
    # every iteration passes through exactly one root child
    assert sum(ch.visits for ch in root.children) == 500
    assert len(root.children) == 9
    for ch in root.children:
        assert 0 <= ch.reward <= ch.visits
        assert ch.visits == 1 + sum(g.visits for g in ch.children)  # its expansion + later passes
    assert [m for m, _, _ in root_table(root)][0] == max(root.children, key=lambda c: c.visits).move


def test_mcts_takes_immediate_win_and_block():
    assert mcts_move(G, "XX.OO....", 200, random.Random(0)) == 2
    assert mcts_move(G, "XX..O....", 300, random.Random(0)) == 2


def test_mcts_trap_position_converges():
    good = set(optimal_moves(TRAP))
    assert sum(mcts_move(G, TRAP, 400, random.Random(k)) in good for k in range(20)) == 20


def test_mcts_never_loses_to_random_and_draws_perfect_as_x():
    rng = random.Random(5)
    p = make_mcts_player(400)
    assert all(play(G, p, random_player, rng) != "O" for _ in range(10))
    assert all(play(G, p, perfect_player, rng) is None for _ in range(5))


def test_nim_exercise():
    assert nim_winning_moves((1, 2, 4)) == [(2, 1)]
    assert nim_winning_moves((1, 3, 5, 7)) == []          # XOR is 0: a lost position
    g = Nim((1, 2, 4))
    assert all(mcts_move(g, g.initial, 1000, random.Random(k)) == (2, 1) for k in range(8))
    # (3, 4, 5): random rollouts carry almost no signal, so the winning move is
    # found rarely even with many iterations (measured: 2 of 20 seeds at 20,000)
    g = Nim((3, 4, 5))
    hits = sum(mcts_move(g, g.initial, 20000, random.Random(k)) == (0, 2) for k in range(8))
    assert hits <= 4


def test_exploration_sweep_values():
    sweep = exploration_sweep()
    assert sweep[0.0] == 0.7 and sweep[4.0] == 0.7
    assert sweep[0.5] == 1.0 and sweep[math.sqrt(2)] == 0.825


def test_exploration_sweep_runs():
    sweep = exploration_sweep(cs=(0.5, math.sqrt(2)), iterations=200, seeds=10)
    assert all(0 <= v <= 1 for v in sweep.values())
    assert sweep[0.5] == 1.0


def test_puct_with_value_function():
    root = puct_search(G, TRAP, 20, uniform_prior, perfect_value)
    assert puct_move(root) in optimal_moves(TRAP)
    assert root.visits == 20
    for k in range(10):
        r = puct_search(G, TRAP, 100, uniform_prior, noisy_value(random.Random(k), 0.5))
        assert puct_move(r) in optimal_moves(TRAP)
    # terminal leaves are scored exactly: a won position is found at once
    assert puct_move(puct_search(G, "XX.OO....", 30, uniform_prior, lambda s: 0.0)) == 2
