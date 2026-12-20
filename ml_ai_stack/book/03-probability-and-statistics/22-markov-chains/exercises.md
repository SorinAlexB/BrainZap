# Exercises: 3.22 Markov chains and the Poisson process

Solutions are in [`solutions/markov_chains_solutions.py`](solutions/markov_chains_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: a Markov language model.** Write `bigram_chain(text)` returning the characters and the character-to-character transition matrix. Sample 200 characters from it starting at a space. What does it get right, and what does a Markov chain of order one forget?
2. **Medium: return times.** Write `mean_return_time(P, state)` using Kac's formula 1/π(state) and check it against the gaps between visits in a long simulation.
3. **Medium: which funnel fix?** Write `improve_funnel(F, src, dst, leave, shift)` that moves probability from leaving to the next stage and returns the new purchase probability from home. Which single 10-point improvement (product, cart or checkout) raises purchases most?
4. **Medium: a non-homogeneous Poisson process.** Write `thinned_poisson(rate_fn, rate_max, horizon)` by thinning: draw a Poisson process at the maximum rate and keep each arrival with probability rate(t)/rate_max. Model daily traffic with rate 1 + sin²(t).
5. **Discussion.** A transformer samples tokens with a 4,096-token context. In what sense is it a Markov chain, what is its state space, and why does nobody compute its stationary distribution?
