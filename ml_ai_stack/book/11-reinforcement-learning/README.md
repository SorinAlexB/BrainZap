# Part 11: Reinforcement learning

This part teaches reinforcement learning from the one-state case to deep methods. You start with bandits and the exploration-exploitation trade-off, formalize sequential decisions as Markov decision processes, solve them exactly with dynamic programming, learn from samples with Monte Carlo and temporal-difference methods, scale up with Q-learning and DQN, and learn policies directly with policy gradients. Actor-critic and PPO, model-based and offline RL are Deep, as is a closing chapter on n-step methods, eligibility traces and linear function approximation. Six chapters are Core; four are Deep.

## What you will be able to do

- Measure regret and compare epsilon-greedy, UCB1 and Thompson sampling.
- Write an MDP, compute returns and solve the Bellman equations for small problems.
- Run policy and value iteration, and learn values from episodes with Monte Carlo and TD(0).
- Implement SARSA, Q-learning and a small DQN, and say why replay and target networks are needed.
- Derive and implement REINFORCE with a baseline, and read PPO as its stabilized successor.
- (Deep) Compute GAE and the PPO clipped objective, plan with Dyna-Q and MPC, and explain extrapolation error and CQL in offline RL.
- (Deep) Implement n-step TD and TD(λ) with traces, approximate values with aggregation and tile coding, and explain the deadly triad.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 11.1 | [Multi-armed bandits](01-bandits/README.md) | Core | ~75 min |
| 11.2 | [Markov decision processes](02-markov-decision-processes/README.md) | Core | ~75 min |
| 11.3 | [Dynamic programming: value and policy iteration](03-dynamic-programming-for-rl/README.md) | Core | ~75 min |
| 11.4 | [Monte Carlo and temporal-difference learning](04-monte-carlo-and-td/README.md) | Core | ~75 min |
| 11.5 | [Q-learning and DQN](05-q-learning-and-dqn/README.md) | Core | ~80 min |
| 11.6 | [Policy gradients and REINFORCE](06-policy-gradients/README.md) | Core | ~80 min |
| 11.7 | [Actor-critic methods and PPO](07-actor-critic-and-ppo/README.md) | Deep | ~80 min |
| 11.8 | [Model-based RL](08-model-based-rl/README.md) | Deep | ~80 min |
| 11.9 | [Offline RL](09-offline-rl/README.md) | Deep | ~80 min |
| 11.10 | [n-step methods, eligibility traces and function approximation](10-n-step-traces-and-function-approximation/README.md) | Deep | ~90 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (11.7 to 11.10); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 3 (probability, expectation, Bayes) and Part 8 (neural networks, PyTorch). If you have implemented Q-learning or a policy-gradient method and can state the Bellman equations, take [placement.yaml](placement.yaml) (10 questions on this part's content, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read the Deep chapters (11.7 to 11.10) whose topics you have not worked with, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) from memory. It has 16 questions, one or more per chapter; the four about Deep chapters are marked "(Deep track)".

- **Fast track (Core chapters only):** answer the 12 questions not marked "(Deep track)". With 9 or more right, go on to [Part 12: Large language models](../12-llms/01-language-modeling/README.md).
- **Whole part (Full track):** answer all 16. With 13 or more right, go on to Part 12.

Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 12: LLMs](../12-llms/01-language-modeling/README.md) uses PPO and the KL-regularized objective in [12.14 (RLHF)](../12-llms/14-rlhf/README.md). Value iteration returns as planning with a learned model in [11.8](08-model-based-rl/README.md), and bandits connect back to [5.6 A/B testing](../05-data-science/06-experiments-and-ab-testing/README.md).
