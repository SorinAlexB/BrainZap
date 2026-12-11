# 4.3 Game playing: minimax and alpha-beta

> Track: **Deep** · Time: ~80 min · Prerequisites: [4.1 Intelligent agents and uninformed search](../01-agents-and-uninformed-search/README.md), [1.3 Recursion, divide and conquer, sorting](../../01-cs-foundations/03-recursion-and-sorting/README.md)
>
> You will be able to: compute the minimax value of a game, implement alpha-beta pruning and prove it returns the same value with fewer nodes, verify by exhaustive search that a tic-tac-toe player never loses, and explain how evaluation functions make search work for big games.

**Origin.** John von Neumann proved the minimax theorem for two-player zero-sum games in 1928 ([von Neumann 1928](#references)). Claude Shannon proposed in 1950 that a computer play chess by minimax search to a fixed depth, scoring the positions there with an evaluation function ([Shannon 1950](#references)). Alpha-beta pruning was found independently by several researchers in the late 1950s, John McCarthy among them; Donald Knuth and Ronald Moore gave the first full analysis in 1975, including its best case ([Knuth & Moore 1975](#references)).

## Why this matters

Search in [4.1](../01-agents-and-uninformed-search/README.md) and [4.2](../02-heuristic-search/README.md) assumed the world only changes when you act. With an opponent, the best plan depends on the best reply, and the reply to that. Minimax is the answer for two-player, zero-sum, perfect-information games, and alpha-beta made it fast enough to beat the world chess champion: IBM's Deep Blue, which ran a massively parallel alpha-beta search, beat Garry Kasparov in a six-game match in 1997 ([Campbell, Hoane & Hsu 2002](#references)). The min-max structure also appears throughout modern ML: a GAN trains a generator to minimise what a discriminator maximises ([9.8](../../09-architectures/08-gans/README.md)), and adversarial training minimises the loss under the worst perturbation an attacker can find ([16.1](../../16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md)). AlphaGo and AlphaZero replaced alpha-beta with Monte Carlo tree search ([4.4](../04-monte-carlo-tree-search/README.md)), but they kept the idea of this chapter: back up values from imagined futures, assuming the opponent plays well.

## Intuition

Two players, MAX and MIN, alternate moves. At the end MAX receives a score and MIN receives its negative (zero-sum), so MAX wants it high and MIN wants it low. Here is a game two moves long: MAX picks a branch, then MIN picks a leaf.

```mermaid
graph TD
    R["MAX: ?"] --> A["MIN: ?"]
    R --> B["MIN: ?"]
    R --> C["MIN: ?"]
    A --> a1[4] & a2[8] & a3[6]
    B --> b1[7] & b2[2] & b3[9]
    C --> c1[1] & c2[5] & c3[3]
```

MIN will pick the smallest leaf under whichever node MAX chooses, so the MIN nodes are worth 4, 2 and 1. MAX picks the largest of those: the root is worth **4**. That backed-up number is the **minimax value**: what MAX gets if both sides play perfectly.

Now watch for wasted work. After the first branch MAX knows it can get 4. In the second branch the second leaf is 2, so MIN can hold MAX to at most 2 there: MAX will never choose this branch, and the leaf 9 does not matter. In the third branch the first leaf is 1, so the 5 and 3 do not matter either. We found the right answer while looking at 6 of 9 leaves. Skipping branches that cannot change the decision is **alpha-beta pruning**.

## The idea, precisely

### Games and the minimax value

A game is a search problem with players: an initial state, `to_move(s)`, `actions(s)`, `result(s, a)`, a terminal test, and `utility(s)` for terminal states, given from MAX's point of view. The minimax value is defined recursively:

```text
                 utility(s)                              if s is terminal
minimax(s) =     max over a of minimax(result(s, a))    if MAX is to move
                 min over a of minimax(result(s, a))    if MIN is to move
```

Playing a move that achieves the maximum (for MAX) is optimal against an optimal opponent, and never worse than that value against any opponent: whatever MIN does, the value MAX can force from the next state is at least the minimax value. Computing it visits the whole game tree: O(bᵐ) time for branching factor b and maximum depth m, and O(b·m) memory with depth-first recursion.

### Alpha-beta

Carry two numbers down the recursion:

- **α**: the best value MAX can already guarantee somewhere on the path from the root (starts at −∞);
- **β**: the best value MIN can already guarantee (starts at +∞).

At a MAX node, as soon as one child's value v reaches v ≥ β, return: MIN, one level up, already has an option worth β and will never let play reach here. At a MIN node, return as soon as v ≤ α. Otherwise raise α (at MAX) or lower β (at MIN) and continue.

**What alpha-beta returns.** Let v be the true minimax value of s and r the value alpha-beta returns when called with window (α, β). Then

```text
if alpha < v < beta:   r = v              (exact)
if v <= alpha:         r <= alpha         (a "fail low": an upper bound)
if v >= beta:          r >= beta          (a "fail high": a lower bound)
```

The proof is by induction on the height of the tree. At a leaf r = v. At a MAX node, every child returns its exact value or a bound on the correct side of the window, so the running maximum equals the true maximum over the children examined so far whenever that maximum is inside the window; if it ever reaches β, the true value is at least as large, so returning early is a correct fail high. MIN nodes are symmetric. Called at the root with (−∞, +∞), every value is inside the window, so **alpha-beta returns exactly the minimax value**. The tests check all three cases of this statement on random trees.

**How much it saves.** It depends on move order. If at every node the best move happens to be tried first, alpha-beta evaluates exactly

```text
b^⌈d/2⌉ + b^⌊d/2⌋ − 1
```

leaves of a uniform tree of depth d, against bᵈ for minimax ([Knuth & Moore 1975](#references)). That is about the square root: with the same time, search twice as deep. With random move order the saving is smaller; Russell and Norvig quote roughly O(b^(3d/4)) for moderate b. In practice, good **move ordering** (try captures first, try the move that was best at the previous depth first) gets close to the best case.

### Depth limits and evaluation functions

Chess has around 35 legal moves per position and games of about 80 plies (a ply is one move by one player), so 35⁸⁰, more than 10¹²³, paths: no search reaches the end. Shannon's plan: stop at a fixed depth and score the position with an **evaluation function** eval(s), an estimate of the minimax value (in chess, a weighted count of material, mobility, king safety). Replace "if s is terminal" in the recursion with "if s is terminal or the depth limit is reached". The answer is only as good as eval, and it suffers from the **horizon effect**: a disaster just beyond the depth limit is invisible. Step 6 shows the effect on a real tic-tac-toe trap.

## Build it

The code is in [`src/adversarial_search.py`](src/adversarial_search.py).

### Step 1: the game

A tic-tac-toe state is a 9-character string read row by row, `.` for empty; X moves first and is MAX. Utility is +1 if X wins, −1 if O wins, 0 for a draw.

```python
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

class TicTacToe:
    initial = "." * 9
    max_player = "X"

    def to_move(self, s):
        return "X" if s.count("X") == s.count("O") else "O"

    def winner(self, s):
        for i, j, k in LINES:
            if s[i] != "." and s[i] == s[j] == s[k]:
                return s[i]
        return None

    def is_terminal(self, s):
        return self.winner(s) is not None or "." not in s

    def actions(self, s):
        return [] if self.is_terminal(s) else [i for i, c in enumerate(s) if c == "."]

    def result(self, s, a):
        return s[:a] + self.to_move(s) + s[a + 1:]

    def utility(self, s):
        w = self.winner(s)
        return 1 if w == "X" else -1 if w == "O" else 0

game = TicTacToe()
s = "XX." "OO." "..."
print(game.to_move(s), game.actions(s), game.utility(game.result(s, 2)))
```

Expected output:

```text
X [2, 5, 6, 7, 8] 1
```

### Step 2: minimax

The recursion, plus a counter of visited states so we can compare costs.

```python
import math

class Counter:
    def __init__(self):
        self.nodes = 0

def minimax_value(game, s, counter=None):
    if counter is not None:
        counter.nodes += 1
    if game.is_terminal(s):
        return game.utility(s)
    values = (minimax_value(game, game.result(s, a), counter) for a in game.actions(s))
    return max(values) if game.to_move(s) == game.max_player else min(values)

c = Counter()
print("value of the empty board:", minimax_value(game, game.initial, c))
print("states visited:", f"{c.nodes:,}")
```

Expected output:

```text
value of the empty board: 0
states visited: 549,946
```

Tic-tac-toe is a draw with perfect play. The full game tree has 549,946 nodes (the root, plus one node for every move sequence, including the 255,168 complete games); this takes about a second in Python.

### Step 3: alpha-beta

```python
def alphabeta_value(game, s, alpha=-math.inf, beta=math.inf, counter=None, order=None):
    if counter is not None:
        counter.nodes += 1
    if game.is_terminal(s):
        return game.utility(s)
    acts = game.actions(s) if order is None else order(game, s, game.actions(s))
    if game.to_move(s) == game.max_player:
        v = -math.inf
        for a in acts:
            v = max(v, alphabeta_value(game, game.result(s, a), alpha, beta, counter, order))
            if v >= beta:
                return v                   # MIN will avoid this node
            alpha = max(alpha, v)
        return v
    v = math.inf
    for a in acts:
        v = min(v, alphabeta_value(game, game.result(s, a), alpha, beta, counter, order))
        if v <= alpha:
            return v                       # MAX will avoid this node
        beta = min(beta, v)
    return v

c = Counter()
print("alpha-beta value:", alphabeta_value(game, game.initial, counter=c))
print("states visited:", f"{c.nodes:,}")
```

Expected output:

```text
alpha-beta value: 0
states visited: 18,297
```

The same value from 30 times fewer states. The tree from the Intuition section confirms which leaves are skipped; `TreeGame` turns nested lists into a game and records the leaves it evaluates.

```python
from adversarial_search import TreeGame

tree = [[4, 8, 6], [7, 2, 9], [1, 5, 3]]
g = TreeGame(tree)
print(alphabeta_value(g, g.initial), "using leaves", g.leaves_seen)
```

Expected output:

```text
4 using leaves [4, 8, 6, 7, 2, 1]
```

### Step 4: move ordering

In tic-tac-toe the centre is usually the strongest square, then the corners. Trying moves in that order makes cut-offs happen earlier.

```python
def center_corners_first(game, s, acts):
    rank = {4: 0, 0: 1, 2: 1, 6: 1, 8: 1, 1: 2, 3: 2, 5: 2, 7: 2}
    return sorted(acts, key=lambda a: rank[a])

c = Counter()
alphabeta_value(game, game.initial, counter=c, order=center_corners_first)
print("with ordering:", f"{c.nodes:,}", "states")
```

Expected output:

```text
with ordering: 7,275 states
```

A further 2.5 times fewer. Ordering never changes the value, only the work.

### Step 5: a player that never loses

The player picks the first move, in centre-corners order, whose alpha-beta value is optimal. A classic test position: X holds two opposite corners and O the centre, O to move. A corner reply loses (X takes another corner and threatens two lines at once); an edge reply holds the draw.

```python
from adversarial_search import best_move, perfect_player, random_player, play, can_lose_against_anyone
import random

s = "X..." "O..." "X"
print({a: minimax_value(game, game.result(s, a)) for a in game.actions(s)})
print("perfect player chooses square", best_move(game, s, order=center_corners_first))
```

Expected output:

```text
{1: 0, 2: 1, 3: 0, 5: 0, 6: 1, 7: 0}
perfect player chooses square 1
```

Values are from X's point of view: O's corner moves (2 and 6) are worth +1 to X, a forced loss for O. Now play 100 games against a random opponent from each side, then check the strongest claim: **no sequence of opponent moves at all** beats the perfect player. `can_lose_against_anyone` walks the tree where our player makes its chosen move and the opponent tries every legal move.

```python
rng = random.Random(0)
as_x = [play(game, perfect_player, random_player, rng) for _ in range(100)]
as_o = [play(game, random_player, perfect_player, rng) for _ in range(100)]
print("as X: wins", as_x.count(1), "draws", as_x.count(0), "losses", as_x.count(-1))
print("as O: wins", as_o.count(-1), "draws", as_o.count(0), "losses", as_o.count(1))
print("perfect vs perfect:", play(game, perfect_player, perfect_player, rng))
print("can X be beaten?", can_lose_against_anyone(game, game.initial, "X"))
print("can O be beaten?", can_lose_against_anyone(game, game.initial, "O"))
```

Expected output:

```text
as X: wins 96 draws 4 losses 0
as O: wins 86 draws 14 losses 0
perfect vs perfect: 0
can X be beaten? False
can O be beaten? False
```

The last two lines are a proof by exhaustion, not a statistical test: every opponent strategy was tried.

### Step 6: depth limits and the horizon effect

Stop at a depth limit and use an evaluation function: the number of lines X could still complete minus the number O could still complete, divided by 9 to stay inside (−1, 1). We ask a depth-limited O what to play in the trap position from Step 5, searching `depth` plies (O's move plus `depth − 1` replies).

```python
from adversarial_search import depth_limited_alphabeta, open_lines_eval

for depth in (1, 2, 3, 4):
    scores = {a: depth_limited_alphabeta(game, game.result(s, a), depth - 1, open_lines_eval)
              for a in center_corners_first(game, s, game.actions(s))}
    choice = min(scores, key=scores.get)            # O minimises; first best in order
    print(f"depth {depth}: O plays {choice}", {a: round(v, 2) for a, v in scores.items()})
```

Expected output:

```text
depth 1: O plays 2 {2: -0.11, 6: -0.11, 1: 0.0, 3: 0.0, 5: 0.0, 7: 0.0}
depth 2: O plays 2 {2: 0.0, 6: 0.0, 1: 0.11, 3: 0.11, 5: 0.11, 7: 0.11}
depth 3: O plays 2 {2: -0.11, 6: -0.11, 1: -0.11, 3: -0.11, 5: -0.11, 7: -0.11}
depth 4: O plays 1 {2: 1, 6: 1, 1: 0.0, 3: 0.0, 5: 0.0, 7: 0.0}
```

A corner looks best to shallow searches: it blocks more of X's lines. The loss it causes happens three plies later (X forks, O blocks one threat, X completes the other), beyond the horizon of depths 1 to 3. At depth 4 the search sees the end of the game and the corners are revealed as losses. Real engines reduce the horizon effect with **quiescence search**: keep searching past the limit while the position is unstable (captures pending in chess, an unanswered threat here).

## Use it

Many move orders lead to the same position (X at 0, O at 4, X at 8 reaches the same board as X at 8, O at 4, X at 0), so the game tree repeats work. Caching values by position, a **transposition table**, is a one-line change with the standard library's `functools.lru_cache`.

```python
from functools import lru_cache

@lru_cache(maxsize=None)
def cached_value(s):
    if game.is_terminal(s):
        return game.utility(s)
    vals = [cached_value(game.result(s, a)) for a in game.actions(s)]
    return max(vals) if game.to_move(s) == "X" else min(vals)

print("value:", cached_value(game.initial), "| distinct positions evaluated:", cached_value.cache_info().currsize)
```

Expected output:

```text
value: 0 | distinct positions evaluated: 5478
```

The same value from 5,478 positions instead of 549,946 tree nodes; using the board's 8 symmetries as well brings it to 765 (exercise 4). Chess engines combine all three tricks of this chapter: alpha-beta, a transposition table, and move ordering informed by that table.

## Common mistakes

- **Mixing up whose utility it is.** Utility must be from one fixed player's point of view (here X), with MAX maximising and MIN minimising it. Returning "+1 for the player who just moved" and still taking max and min breaks everything. (The alternative, *negamax*, negates the value at each level; pick one convention.)
- **Trusting an alpha-beta value outside its window.** Called with a narrow window, alpha-beta returns a bound, not the value. At the root, compare child values only against the current best, as `best_move` does, and never report a pruned child's number as its value.
- **Checking the depth limit before the terminal test.** Then a finished game gets the evaluation function's guess instead of its true utility.
- **Pruning with the wrong inequality direction.** At a MAX node cut when v ≥ β; at a MIN node cut when v ≤ α. Swapping them returns wrong values; tests against plain minimax catch it.
- **Believing a shallow search.** Step 6 shows a depth-3 search choosing a losing move with confidence. A deeper search, quiescence, or a better evaluation function is the fix; more confidence in the number is not.

## Summary

- Minimax backs up utilities from the leaves: max at MAX's turn, min at MIN's. Its value is what MAX can force against any opponent.
- Alpha-beta carries α (MAX's guarantee) and β (MIN's guarantee) and cuts a branch when α ≥ β; with window (−∞, ∞) it returns exactly the minimax value.
- With perfect move ordering alpha-beta evaluates b^⌈d/2⌉ + b^⌊d/2⌋ − 1 leaves instead of bᵈ: twice the depth for the same time.
- Tic-tac-toe: 549,946 tree nodes for minimax, 18,297 for alpha-beta, 7,275 with move ordering, 5,478 distinct positions; value 0 (draw); the perfect player was verified unbeatable against every opponent strategy.
- Big games need a depth limit and an evaluation function, which brings the horizon effect.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). When no good evaluation function exists, sampling helps: [4.4 Monte Carlo tree search](../04-monte-carlo-tree-search/README.md).

## References

- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Chapter 5 (adversarial search and games).
- von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100, 295–320. https://doi.org/10.1007/BF01448847
- Shannon, C. E. (1950). Programming a computer for playing chess. *Philosophical Magazine*, 41(314), 256–275. https://doi.org/10.1080/14786445008521796
- Knuth, D. E., Moore, R. W. (1975). An analysis of alpha-beta pruning. *Artificial Intelligence*, 6(4), 293–326. https://doi.org/10.1016/0004-3702(75)90019-3
- Bouton, C. L. (1901). Nim, a game with a complete mathematical theory. *Annals of Mathematics*, 3(1/4), 35–39. https://doi.org/10.2307/1967631
- Campbell, M., Hoane, A. J., Hsu, F. (2002). Deep Blue. *Artificial Intelligence*, 134(1–2), 57–83. https://doi.org/10.1016/S0004-3702(01)00129-1
- Python Software Foundation. `functools.lru_cache`. https://docs.python.org/3/library/functools.html#functools.lru_cache
