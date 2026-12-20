# Exercises: 8.12 Why deep networks work

Solutions are in [`solutions/deep_theory_solutions.py`](solutions/deep_theory_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: count by hand.** Write `max_regions_shallow(width)` and `sawtooth_shallow_units(depth)`. How many shallow units does the depth-20 sawtooth need, and how many does the tent network use?
2. **Medium: the trace of the Hessian.** Write `hessian_trace(model, loss_fn)` with Hutchinson's estimator, E[vᵀHv] over random ±1 vectors. Track the trace alongside the top eigenvalue in step 3: do they move together?
3. **Medium: permutation symmetry.** Write `permute_hidden(model, perm)` that reorders the first hidden layer's units without changing the function. Why does this symmetry alone guarantee that two independently trained networks are usually *not* linearly connected?
4. **Hard: sharpness-aware minimisation.** Write `sam_step(model, loss_fn, opt, rho)`. Train the spiral network of step 3 with SGD and with SAM at the same learning rate, and compare the final sharpness.
5. **Hard: catapults.** Rerun step 3 with learning rate 2.0 and sharpness measured every 50 steps. Describe what happens when sharpness exceeds 2/η, and look at the loss at the same steps.
