# 4.4 Monte Carlo tree search

> Track: **Deep** · Time: ~75 min · Prerequisites: [4.3 Game playing: minimax and alpha-beta](../03-adversarial-search/README.md), [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md)
>
> You will be able to: explain the explore-exploit trade-off with the UCB1 rule, implement Monte Carlo tree search with UCT selection, measure how its play converges to optimal as iterations grow, and describe how AlphaGo and AlphaZero combine the same search with neural networks.

**Origin.** Rémi Coulom coined the name "Monte Carlo tree search" in 2006 for the method behind his Go program Crazy Stone ([Coulom 2006](#references)). In the same year Levente Kocsis and Csaba Szepesvári published UCT ("UCB applied to trees"), which chooses moves inside the tree with the UCB1 bandit rule of Auer, Cesa-Bianchi and Fischer ([Kocsis & Szepesvári 2006](#references); [Auer et al. 2002](#references)).

## Why this matters

Alpha-beta ([4.3](../03-adversarial-search/README.md)) needs an evaluation function for positions it cannot search to the end. For chess, people wrote good ones by hand. For Go, with around 250 legal moves per position and games of about 150 moves, nobody could: a Go position's worth depends on subtle, global patterns. MCTS needs no evaluation function, only the rules: it estimates how good a move is by playing many fast random games from it, and spends more of those games on the moves that look promising. Within a few years it lifted Go programs to strong amateur level, and DeepMind's AlphaGo, which combined MCTS with neural networks, beat the professional Fan Hui 5 games to 0 in 2015 ([Silver et al. 2016](#references)) and then Lee Sedol 4 games to 1 in March 2016. The same search, guided by learned networks, drives AlphaZero ([Silver et al. 2018](#references)) and appears in LLM reasoning, where the "moves" are reasoning steps and a model scores partial solutions ([Hao et al. 2023](#references)): it is one concrete form of spending more compute at test time ([12.16](../../12-llms/16-reasoning-models/README.md)).

## Intuition

### A casino first

You face three slot machines with unknown payout rates. Every pull either earns money (exploit what you know) or teaches you about a machine you have rarely tried (explore). Pull only the current best and you may never notice a better machine; pull at random and you waste money on bad ones. This is the **multi-armed bandit** problem ([11.1](../../11-reinforcement-learning/01-bandits/README.md)).

The **UCB1** rule resolves it with optimism: score each machine by its average payout plus a bonus that is large when the machine has been tried rarely, and pull the highest score. A rarely tried machine might be good, so it gets the benefit of the doubt; as it is tried more, the bonus shrinks and its score settles to its true average.

### From bandits to trees

At the root of a game tree every legal move is a slot machine whose payout is "did I win the game?". MCTS grows a tree of positions, one node per iteration, and repeats four steps:

```mermaid
graph LR
    A["1. Selection: walk down the tree, at each node pick the child with the best UCB score"] --> B["2. Expansion: add one new child for a move not tried yet"]
    B --> C["3. Simulation: from the new position, play random moves to the end"]
    C --> D["4. Backpropagation: add 1 visit and the result (win 1, draw 0.5, loss 0) to every node on the path"]
    D --> A
```

After thousands of iterations, the tree is deep along promising lines and shallow elsewhere, and the move at the root that was visited most is played. Each node's average is a noisy estimate of how good the position is, and the estimates improve where they matter most, because that is where the search spends its iterations.

## The idea, precisely

### UCB1

For arm j, let x̄ⱼ be its average reward so far (rewards in [0, 1]), nⱼ the number of times it was pulled, and n the total number of pulls. UCB1 pulls

```text
argmax over j of   x̄ⱼ + c · sqrt( ln n / nⱼ )        (arms with nⱼ = 0 first)
```

with c = √2 in the original analysis. The bonus comes from a concentration inequality (Hoeffding's): after nⱼ samples, the true mean exceeds x̄ⱼ + sqrt(2 ln n / nⱼ) with probability at most n⁻⁴. So the score is an upper confidence bound that fails ever more rarely as n grows. Auer, Cesa-Bianchi and Fischer proved that the expected **regret** (the reward lost compared with always pulling the best arm) grows only logarithmically in n: a suboptimal arm is pulled O(ln n) times.

### UCT

MCTS with UCB1 as the selection rule is **UCT**. At a node visited N times, choose the child maximising

```text
Q(child) + c · sqrt( ln N / n(child) )
Q(child) = total reward of the child / n(child),  from the point of view of the player who moves at the node
```

The perspective matters in a two-player game: a node's statistics must be kept for the player who made the move into it, so that each player, at its own turn, picks the child that is best for itself. That is the MCTS analogue of minimax's alternating max and min. With the bonus, the visit counts behave like minimax in the limit: Kocsis and Szepesvári proved that the probability of choosing a suboptimal move at the root goes to zero as the number of iterations grows.

Three practical choices:

- **Final move:** play the most-visited root child. It is more stable than the highest average, which may rest on a handful of lucky rollouts.
- **The constant c:** √2 is the textbook value for rewards in [0, 1]; in practice it is tuned (exercise 3 sweeps it).
- **Rollout policy:** uniformly random moves are cheap but noisy. A smarter rollout, or no rollout at all but a learned evaluation, is where the strength of modern programs comes from.

### How AlphaGo and AlphaZero changed it

AlphaGo ([Silver et al. 2016](#references)) kept the four steps but added two networks. A **policy network** trained on expert games gave a prior probability P(s, a) for each move, used in selection so that likely-good moves are explored first. A **value network** estimated the winner from a position, and leaf evaluations mixed it with a fast rollout. AlphaGo Zero and AlphaZero ([Silver et al. 2017](#references); [Silver et al. 2018](#references)) dropped rollouts entirely, trained a single network with a policy head and a value head from self-play alone, and select with the **PUCT** rule

```text
Q(s, a) + c_puct · P(s, a) · sqrt( N(s) ) / (1 + n(s, a))
```

where the exploration bonus is now shaped by the network's prior. Self-play then closes a loop: search makes better moves than the raw policy network, the network is trained to imitate the search, and the improved network makes the next search stronger. Exercise 5 builds a small PUCT search with a value function in place of rollouts.

## Build it

The code is in [`src/mcts_uct.py`](src/mcts_uct.py), with its own copy of tic-tac-toe and an exact minimax solver (`ttt_value`, `optimal_moves`) so we can check MCTS against the truth.

### Step 1: UCB1 on a three-armed bandit

Arms pay 1 with probability 0.2, 0.5 and 0.6.

```python
import math
import random

def ucb1_score(mean, n_arm, n_total, c=math.sqrt(2)):
    if n_arm == 0:
        return math.inf
    return mean + c * math.sqrt(math.log(n_total) / n_arm)

def run_ucb1(probs, steps, rng, c=math.sqrt(2)):
    k = len(probs)
    pulls, wins = [0] * k, [0.0] * k
    for t in range(1, steps + 1):
        arm = max(range(k), key=lambda i: ucb1_score(wins[i] / pulls[i] if pulls[i] else 0.0,
                                                     pulls[i], t, c))
        pulls[arm] += 1
        wins[arm] += 1.0 if rng.random() < probs[arm] else 0.0
    return pulls

for steps in (100, 1_000, 10_000):
    pulls = run_ucb1([0.2, 0.5, 0.6], steps, random.Random(0))
    print(f"{steps:>6} pulls: {pulls}  best arm share {pulls[2] / steps:.2f}")
```

Expected output:

```text
   100 pulls: [16, 21, 63]  best arm share 0.63
  1000 pulls: [77, 209, 714]  best arm share 0.71
 10000 pulls: [127, 693, 9180]  best arm share 0.92
```

The worst arm (0.2) gets 127 of 10,000 pulls. The 0.5 arm is closer to the best and takes longer to rule out, but its share falls too, from 21% to 7%. That slow growth of mistakes is the logarithmic regret in action.

### Step 2: tree nodes and UCT selection

A node stores its state, its parent, the move that led to it, the player who made that move, the moves not yet expanded, its children, its visit count and its total reward (for the player who moved into it).

```python
from dataclasses import dataclass, field
from mcts_uct import TicTacToe, optimal_moves, ttt_value

@dataclass
class MCTSNode:
    state: str
    parent: "MCTSNode | None"
    move: int | None
    just_moved: str | None
    untried: list
    children: list = field(default_factory=list)
    visits: int = 0
    reward: float = 0.0

    def uct_child(self, c):
        log_n = math.log(self.visits)
        return max(self.children,
                   key=lambda ch: ch.reward / ch.visits + c * math.sqrt(log_n / ch.visits))
```

### Step 3: the four-step loop

```python
def random_rollout(game, s, rng):
    while not game.is_terminal(s):
        s = game.result(s, rng.choice(game.actions(s)))
    return game.winner(s)

def reward_for(player, winner):
    return 0.5 if winner is None else 1.0 if winner == player else 0.0

def mcts(game, root_state, iterations, rng, c=math.sqrt(2)):
    to_move = game.to_move(root_state)
    root = MCTSNode(root_state, None, None, "O" if to_move == "X" else "X",
                    list(game.actions(root_state)))
    for _ in range(iterations):
        node, s = root, root_state
        while not node.untried and node.children:            # 1. selection
            node = node.uct_child(c)
            s = node.state
        if node.untried:                                      # 2. expansion
            a = node.untried.pop(rng.randrange(len(node.untried)))
            mover = game.to_move(s)
            s = game.result(s, a)
            child = MCTSNode(s, node, a, mover, list(game.actions(s)))
            node.children.append(child)
            node = child
        winner = random_rollout(game, s, rng)                 # 3. simulation
        while node is not None:                               # 4. backpropagation
            node.visits += 1
            node.reward += reward_for(node.just_moved, winner)
            node = node.parent
    return root

def mcts_move(game, s, iterations, rng, c=math.sqrt(2)):
    root = mcts(game, s, iterations, rng, c)
    return max(root.children, key=lambda ch: ch.visits).move
```

### Step 4: watch it think

The trap position from 4.3: X holds opposite corners, O the centre, O to move. The edges (1, 3, 5, 7) draw; the corners (2, 6) lose. We print the three most visited moves with their visit counts and average reward for O.

```python
game = TicTacToe()
trap = "X..." "O..." "X"
print("optimal moves for O:", optimal_moves(trap))
for iterations in (20, 200, 2_000):
    root = mcts(game, trap, iterations, random.Random(1))
    top = sorted(root.children, key=lambda ch: -ch.visits)[:3]
    print(f"{iterations:>5} iterations:",
          ", ".join(f"move {ch.move}: {ch.visits} visits, Q={ch.reward / ch.visits:.2f}" for ch in top))
```

Expected output:

```text
optimal moves for O: [1, 3, 5, 7]
   20 iterations: move 7: 5 visits, Q=0.50, move 5: 5 visits, Q=0.70, move 2: 3 visits, Q=0.33
  200 iterations: move 7: 44 visits, Q=0.59, move 3: 41 visits, Q=0.57, move 5: 38 visits, Q=0.55
 2000 iterations: move 1: 455 visits, Q=0.55, move 3: 450 visits, Q=0.55, move 7: 430 visits, Q=0.54
```

The four edge moves soak up the visits; the losing corners get fewer and fewer. The averages drift toward 0.5, the value of a draw, as the search sees more of what optimal play looks like. With 20 iterations the numbers are noise: a losing corner (move 2) is still among the top three.

### Step 5: how fast does it converge?

For each iteration budget, run MCTS with 50 different seeds on the trap position and count how often it picks an optimal move. Then let MCTS play O against a perfect X 20 times (a perfect player never loses, so the best MCTS can do is draw).

```python
from mcts_uct import make_mcts_player, perfect_player, play

good = set(optimal_moves(trap))
for iterations in (25, 100, 400, 1_600):
    hits = sum(mcts_move(game, trap, iterations, random.Random(k)) in good for k in range(50))
    rng = random.Random(7)
    games = [play(game, perfect_player, make_mcts_player(iterations), rng) for _ in range(20)]
    print(f"{iterations:>5} iterations: optimal in trap {hits}/50, "
          f"vs perfect X: {games.count(None)} draws, {games.count('X')} losses")
```

Expected output:

```text
   25 iterations: optimal in trap 31/50, vs perfect X: 6 draws, 14 losses
  100 iterations: optimal in trap 35/50, vs perfect X: 6 draws, 14 losses
  400 iterations: optimal in trap 50/50, vs perfect X: 17 draws, 3 losses
 1600 iterations: optimal in trap 50/50, vs perfect X: 20 draws, 0 losses
```

Random play would pick an optimal move 4 times out of 6 (33 of 50 on average), so 25 and 100 iterations are no better than chance in this position. By 400 iterations MCTS always avoids the trap, and by 1,600 it never loses a game to perfect play. No evaluation function was written: the only knowledge used is the rules.

## Use it

There is no MCTS in NumPy or scikit-learn; game libraries ship their own. The trustworthy reference here is the exact solver. We sample 100 random positions where the choice matters (some moves are optimal and some are not) and measure how often MCTS picks an optimal move.

```python
rng = random.Random(3)
positions = []
while len(positions) < 100:
    s = game.initial
    for _ in range(rng.randint(1, 6)):
        if game.is_terminal(s):
            break
        s = game.result(s, rng.choice(game.actions(s)))
    if not game.is_terminal(s) and 0 < len(optimal_moves(s)) < len(game.actions(s)):
        positions.append(s)

for iterations in (50, 200, 800, 3_200):
    agree = sum(mcts_move(game, s, iterations, random.Random(i)) in optimal_moves(s)
                for i, s in enumerate(positions))
    print(f"{iterations:>4} iterations: optimal move in {agree}/100 positions")
```

Expected output:

```text
  50 iterations: optimal move in 76/100 positions
 200 iterations: optimal move in 80/100 positions
 800 iterations: optimal move in 93/100 positions
3200 iterations: optimal move in 100/100 positions
```

Agreement climbs from 76% to 100% as iterations grow, as the UCT consistency result promises. Exercise 4 shows the other side: in Nim, where random rollouts are nearly uninformative, MCTS on the heaps (3, 4, 5) picks the winning move in only 2 of 20 seeds even at 20,000 iterations, on a position that alpha-beta solves instantly.

## Common mistakes

- **Backing up rewards from the wrong perspective.** Each node must hold the reward for the player who moved into it. If every node stores X's reward, O will select the moves that are best for X. Symptom: MCTS plays well as one side and terribly as the other.
- **Choosing the final move by highest average.** A child visited 3 times with 3 wins beats one with 900 wins out of 1,500 on average, but not in reliability. Use visit counts (or require a minimum count).
- **Forgetting that rollouts are biased.** A random rollout assumes both sides play randomly. In positions where one precise move matters (Nim, tactical chess), the estimates are poor; more iterations help slowly, better rollouts or a value function help fast.
- **Mis-scaling the exploration constant.** The √2 assumes rewards in [0, 1]. With rewards in [−1, 1] or in points, rescale or retune c, or the search will explore far too much or too little.
- **Comparing budgets in iterations when costs differ.** An iteration with a neural network evaluation can cost a thousand times more than a random rollout. Compare at equal time.

## Summary

- UCB1 scores an arm by mean + c·sqrt(ln n / nⱼ): optimism under uncertainty, with regret growing only logarithmically.
- MCTS repeats selection (UCB down the tree), expansion (one new node), simulation (random playout) and backpropagation (update visits and rewards on the path).
- Keep statistics from the point of view of the player who moved into a node; play the most-visited root move.
- UCT converges to minimax play as iterations grow: on tic-tac-toe it avoided the trap in 50 of 50 runs at 400 iterations and drew every game against perfect play at 1,600, with no evaluation function.
- AlphaGo added a policy network (priors) and a value network; AlphaZero replaced rollouts with the value network and used PUCT selection, trained by self-play.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md). Next, a different kind of search: [4.5 Constraint satisfaction](../05-constraint-satisfaction/README.md).

## References

- Coulom, R. (2006). Efficient selectivity and backup operators in Monte-Carlo tree search. In *Computers and Games (CG 2006)*, Lecture Notes in Computer Science 4630, 72–83. Springer, 2007. https://doi.org/10.1007/978-3-540-75538-8_7
- Kocsis, L., Szepesvári, C. (2006). Bandit based Monte-Carlo planning. In *Machine Learning: ECML 2006*, Lecture Notes in Computer Science 4212, 282–293. Springer. https://doi.org/10.1007/11871842_29
- Auer, P., Cesa-Bianchi, N., Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*, 47, 235–256. https://doi.org/10.1023/A:1013689704352
- Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature*, 529, 484–489. https://doi.org/10.1038/nature16961
- Silver, D., et al. (2017). Mastering the game of Go without human knowledge. *Nature*, 550, 354–359. https://doi.org/10.1038/nature24270
- Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science*, 362(6419), 1140–1144. https://doi.org/10.1126/science.aar6404
- Browne, C. B., et al. (2012). A survey of Monte Carlo tree search methods. *IEEE Transactions on Computational Intelligence and AI in Games*, 4(1), 1–43. https://doi.org/10.1109/TCIAIG.2012.2186810
- Hao, S., Gu, Y., Ma, H., Hong, J. J., Wang, Z., Wang, D. Z., Hu, Z. (2023). Reasoning with language model is planning with world model. *EMNLP 2023*. https://arxiv.org/abs/2305.14992
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson. Section 5.4 (Monte Carlo tree search).
