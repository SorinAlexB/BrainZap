# Cheatsheet: Part 4, Roots of AI

Classical AI: search, games, logic, planning, rules, evolution. Only 4.1 and 4.2 are Core.

## Key ideas and formulas
- **Search problem**: initial state, actions, transition model, goal test, action costs. All search algorithms share one loop and differ in which frontier node comes out next: FIFO gives BFS, lowest g(n) gives UCS, LIFO gives DFS.
- **A\***: expand the smallest f(n) = g(n) + h(n); UCS uses g alone, greedy best-first h alone. Admissible: h never overestimates (optimal for tree search; graph search with a closed set needs consistency). Consistent: h(n) ≤ c(n, a, n′) + h(n′) (no state is reopened). Weighted A\* (f = g + w·h) gives a cost bound of w·C\*.
- **Minimax and alpha-beta**: cut a branch when α ≥ β; with perfect ordering alpha-beta evaluates b^⌈d/2⌉ + b^⌊d/2⌋ − 1 leaves instead of bᵈ.
- **UCB1**: mean + c·√(ln n / nⱼ). MCTS = selection, expansion, simulation, backpropagation; play the most-visited root move.
- **CSP**: variables, domains, constraints; MRV picks the variable, LCV orders values; AC-3 is O(c·d³); tree-structured CSPs solve in O(n·d²).
- **Logic**: KB ⊨ α iff KB ∧ ¬α is unsatisfiable; truth tables take 2ⁿ steps; resolution is sound and refutation-complete.
- **STRIPS**: result(s, a) = (s − del) ∪ add. h_max is admissible; h_add and h_FF are not.
- **Certainty factors**: x + y(1 − x) for same sign; (x + y)/(1 − min(|x|, |y|)) for opposite signs. Fuzzy AND, OR, NOT are min, max, 1 − μ.
- **Evolution**: evaluate, select, vary; ES gradient of the smoothed objective ∇J = E[f(θ+σε) ε]/σ.

## Use X when
- Fewest actions: BFS or IDS. Cheapest: UCS (goal test on removal). Memory is tight: DFS (O(b·m) memory) or iterative deepening (BFS's answer, time overhead about b/(b − 1)).
- A good heuristic exists: A\*; memory-bound: IDA\*. A dominating admissible heuristic expands fewer nodes.
- Two-player game: alpha-beta; huge branching or no evaluation function: MCTS/UCT.
- Constraints: backtracking with MRV, forward checking or MAC; huge problems without need to prove unsatisfiability: min-conflicts.
- Definite (Horn) clauses: forward chaining (linear) or backward chaining.
- Black-box objective with no gradient: GA, ES or DE; when gradients exist, use them.

## Pitfalls
- Classify the environment (observable, deterministic, sequential, static, discrete, single-agent) before choosing a method.
- Big games need a depth limit and an evaluation function, which brings the horizon effect.
- Arc consistency does not prove solvability. First-order entailment is only semidecidable.
- Planning goals interact: solving them one at a time can undo earlier work (Sussman anomaly).
- Certainty factors match probability only under independence; fuzzy degrees are not probabilities; rule bases are brittle (knowledge acquisition bottleneck).
- Local search ends in the nearest local minimum.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [4.1](../book/04-roots-of-ai/01-agents-and-uninformed-search/README.md) | Intelligent agents and uninformed search | Core |
| [4.2](../book/04-roots-of-ai/02-heuristic-search/README.md) | Heuristic search and A* | Core |
| [4.3](../book/04-roots-of-ai/03-adversarial-search/README.md) | Game playing: minimax and alpha-beta | Deep |
| [4.4](../book/04-roots-of-ai/04-monte-carlo-tree-search/README.md) | Monte Carlo tree search | Deep |
| [4.5](../book/04-roots-of-ai/05-constraint-satisfaction/README.md) | Constraint satisfaction | Deep |
| [4.6](../book/04-roots-of-ai/06-logic-and-knowledge-representation/README.md) | Logic and knowledge representation | Deep |
| [4.7](../book/04-roots-of-ai/07-classical-planning/README.md) | Classical planning | Deep |
| [4.8](../book/04-roots-of-ai/08-expert-systems-and-fuzzy-logic/README.md) | Expert systems and fuzzy logic | Deep |
| [4.9](../book/04-roots-of-ai/09-evolutionary-algorithms/README.md) | Evolutionary algorithms | Deep |

[Part README](../book/04-roots-of-ai/README.md). Core = Fast track; Deep = Full track only.

