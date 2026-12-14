# Cheatsheet: Part 11, Reinforcement learning

## Formulas (all symbols defined)
- **Bandit regret**: R_T = Σ_a Δ(a) E[N_a(T)] (Δ(a) = gap of arm a). Greedy and constant-ε epsilon-greedy have linear regret; the best possible is logarithmic (Lai and Robbins 1985). UCB1 pulls argmax Q(a) + √(2 ln t / N_a), regret O(Σ ln T / Δ). Thompson sampling samples each arm's Beta posterior; a 0/1 reward r updates it to Beta(α + r, β + 1 − r).
- **MDP** (S, A, p, r, γ): return G_t = R_{t+1} + γ G_{t+1}; v_π(s) = E_π[G_t | S_t = s]. Bellman expectation v_π(s) = Σ_a π(a|s)[r(s, a) + γ Σ p(s′|s, a) v_π(s′)]; matrix form v_π = (I − γ P_π)⁻¹ r_π. Bellman optimality v*(s) = max_a [r(s, a) + γ Σ p(s′|s, a) v*(s′)].
- **DP**: T_π v = r_π + γ P_π v is a γ-contraction; stopping below θ guarantees error below γθ/(1 − γ) (γ < 1; no such bound for γ = 1).
- **TD(0)**: V(S_t) toward R_{t+1} + γ V(S_{t+1}); TD error δ_t; G_t − V(S_t) = Σ_k γ^k δ_{t+k}. **SARSA**: Q(S, A) += α [R + γ Q(S′, A′) − Q(S, A)]. **Q-learning**: Q(S, A) += α [R + γ max_a′ Q(S′, a′) − Q(S, A)].
- **DQN target**: y = r + γ (1 − d) max_a′ Q_θ⁻(s′, a′), no gradient through y. **Double DQN**: y = r + γ (1 − d) Q_θ⁻(s′, argmax_a′ Q_θ(s′, a′)).
- **Policy gradient**: ∇J = E[Σ_t G_t ∇log π_θ(A_t | S_t)]; softmax policy ∇ log π(a) = e_a − π; a baseline b(S_t) leaves the expectation unchanged.
- **GAE**: Σ_l (γλ)^l δ_{t+l}, computed by Â_t = δ_t + γλ Â_{t+1}. **PPO**: maximise min(r Â, clip(r, 1 − ε, 1 + ε) Â), r = π_new/π_old.
- **Dyna-Q+**: planned reward r + κ√τ, τ = real steps since (s, a) was last tried.
- **Model-based**: model error ε gives value error at most (ε_r + γ ε_P ‖V‖_∞)/(1 − γ). **CQL** penalty α (log Σ_a exp Q − Q(s, a_D)).

## Use X when
- Bandits: UCB1 or Thompson sampling (works very well in practice), not greedy.
- Known small MDP: solve v_π exactly with the matrix form; value or policy iteration (needs the full model).
- Unknown model, episodic: Monte Carlo (unbiased, high variance, complete episodes) or TD (lower variance, biased while V is wrong).
- Learning an optimal policy off-policy: Q-learning; DQN with replay, target network and Double DQN for large state spaces.
- On-policy that accounts for exploration risk: SARSA.
- Differentiable stochastic policy: REINFORCE with a baseline; actor-critic with GAE and PPO for stable updates; GRPO replaces the critic by a group baseline.
- Real-step-limited problems: Dyna-Q or MPC with a learned model.
- Fixed logged data: start with behaviour cloning as a baseline, then CQL, BCQ or IQL.

## Pitfalls
- A time-limit cut is not a terminal state: bootstrap with V(S_T), use 0 only at a true terminal state.
- Q-learning can fall off the cliff while exploring; SARSA learns the safer path.
- REINFORCE is unbiased but high-variance. PPO's clip does not bound the KL: monitor clip fraction and approximate KL.
- Model errors are amplified by the effective horizon; one-step error says little about long rollouts. A deterministic model is wrong when the world changes.
- Offline: plain FQI overestimates unsupported actions; too large a CQL α collapses to the behaviour policy; behaviour cloning error compounds with the square of the horizon.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [11.1](../book/11-reinforcement-learning/01-bandits/README.md) | Multi-armed bandits | Core |
| [11.2](../book/11-reinforcement-learning/02-markov-decision-processes/README.md) | Markov decision processes | Core |
| [11.3](../book/11-reinforcement-learning/03-dynamic-programming-for-rl/README.md) | Dynamic programming: value and policy iteration | Core |
| [11.4](../book/11-reinforcement-learning/04-monte-carlo-and-td/README.md) | Monte Carlo and temporal-difference learning | Core |
| [11.5](../book/11-reinforcement-learning/05-q-learning-and-dqn/README.md) | Q-learning and DQN | Core |
| [11.6](../book/11-reinforcement-learning/06-policy-gradients/README.md) | Policy gradients and REINFORCE | Core |
| [11.7](../book/11-reinforcement-learning/07-actor-critic-and-ppo/README.md) | Actor-critic methods and PPO | Deep |
| [11.8](../book/11-reinforcement-learning/08-model-based-rl/README.md) | Model-based RL | Deep |
| [11.9](../book/11-reinforcement-learning/09-offline-rl/README.md) | Offline RL | Deep |

[Part README](../book/11-reinforcement-learning/README.md). Core = Fast track; Deep = Full track only.

