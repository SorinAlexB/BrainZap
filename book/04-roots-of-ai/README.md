# Part 4: Roots of AI

This part covers the classical, pre-deep-learning core of AI: agents that act in an environment and the search algorithms that let them plan. You start with the agent model and uninformed search, then add heuristics and A*. Deep chapters cover game playing with minimax and alpha-beta, Monte Carlo tree search, constraint satisfaction, logic and knowledge representation, classical planning, expert systems and fuzzy logic, and evolutionary algorithms. Only the first two chapters are Core; the other seven are Deep.

## What you will be able to do

- Describe a problem as an agent, an environment, states, actions and costs.
- Implement breadth-first, depth-first and iterative-deepening search and state their time and memory.
- Implement A*, design admissible and consistent heuristics, and explain why they give optimal paths.
- Choose among search, game-tree, constraint, logic and evolutionary methods for a given problem (Deep).

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 4.1 | [Intelligent agents and uninformed search](01-agents-and-uninformed-search/README.md) | Core | ~75 min |
| 4.2 | [Heuristic search and A*](02-heuristic-search/README.md) | Core | ~75 min |
| 4.3 | [Game playing: minimax and alpha-beta](03-adversarial-search/README.md) | Deep | ~80 min |
| 4.4 | [Monte Carlo tree search](04-monte-carlo-tree-search/README.md) | Deep | ~75 min |
| 4.5 | [Constraint satisfaction](05-constraint-satisfaction/README.md) | Deep | ~80 min |
| 4.6 | [Logic and knowledge representation](06-logic-and-knowledge-representation/README.md) | Deep | ~85 min |
| 4.7 | [Classical planning](07-classical-planning/README.md) | Deep | ~90 min |
| 4.8 | [Expert systems and fuzzy logic](08-expert-systems-and-fuzzy-logic/README.md) | Deep | ~85 min |
| 4.9 | [Evolutionary algorithms](09-evolutionary-algorithms/README.md) | Deep | ~90 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 1 (graphs, queues, complexity and logic). If you have implemented BFS, Dijkstra and A* and can explain admissibility, take [placement.yaml](placement.yaml) (10 questions on the content of this part, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** skim the `why` of the questions you missed, then take the checkpoint.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (12 questions) from memory. Questions 1-5 cover the Core chapters and questions 6-12 cover one Deep chapter each, marked "(Deep track)". On the Fast track, 4 or more of questions 1-5 is a pass. If you read the whole part, 10 or more of 12 is a pass. Then go on to [Part 5: Data science and data engineering](../05-data-science/01-pandas-essentials/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

Reinforcement learning in [Part 11](../11-reinforcement-learning/01-bandits/README.md) learns what search computes explicitly; Monte Carlo tree search (4.4) is the planning half of AlphaZero-style systems, and the agent loop in [Part 13](../13-llm-and-agent-engineering/01-prompting/README.md) revisits the agent model of 4.1.
