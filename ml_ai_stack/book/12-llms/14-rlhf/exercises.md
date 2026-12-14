# Exercises: 12.14 RLHF: reward models and PPO for LLMs

Solutions are in [`solutions/rlhf_solutions.py`](solutions/rlhf_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: Bradley-Terry by hand.** A reward model scores the chosen answer 2.0 and the rejected one 0.5. What preference probability does it imply, what is the loss on this pair, and what are the gradients of the loss with respect to the two scores? What changes if both scores are increased by 10?
2. **Medium: the noise ceiling.** Write `label_noise_ceiling(true_gap)` that returns the best accuracy any model can reach on Bradley-Terry labels, given the true score gaps of the pairs. Check it by simulation: label 100,000 pairs with gap 1.0 and count how often the label agrees with the better answer.
3. **Medium: GAE at its extremes.** Write `discounted_returns(rewards, gamma)`. Then show with `gae` from `src/rlhf.py` that λ = 1 gives advantages equal to returns minus values, and λ = 0 gives the one-step TD errors r_t + γV(s_{t+1}) − V(s_t).
4. **Hard: estimating the KL.** PPO-RLHF estimates KL(π ‖ π_ref) from samples of π. Write `kl_estimators(logp, ref_logp)` returning the per-sample estimators k1 = log π − log π_ref and k3 = (ρ − 1) − log ρ with ρ = π_ref / π. On two categorical distributions, show both are unbiased (their means over many samples approach the exact KL), that k3 is never negative, and compare their variances.
