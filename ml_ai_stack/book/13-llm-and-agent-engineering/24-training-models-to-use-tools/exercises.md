# Exercises: 13.24 Training models to use tools

Solutions are in [`solutions/tool_learning_solutions.py`](solutions/tool_learning_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: read a mask.** For the trace `12*34=[12*34|408]408` followed by an end-of-line, which characters are trained? Write `trained_characters(trace)` that returns them as a string, using `loss_mask`, and check your answer.
2. **Easy: gain in nats.** Without the call the model gives the right answer probability 0.002; with the call and its result in front, 0.9. What is the Toolformer gain? With τ = 2, is the call kept? Write `gain_from_probs(p_without, p_with)`.
3. **Medium: a trace that recovers from an error.** Write `error_recovery_trace(q, answer, bad_expr)` that produces a trace in which the model first makes a malformed call with `bad_expr`, receives `E`, then makes the correct call and answers. Make sure `loss_mask` masks both tool outputs, and explain in the docstring why such traces belong in the training data.
4. **Medium: how many samples per question?** If the model solves a question with probability p per sample, what is the chance that at least one of k samples is correct? Write `coverage(p, k)` and `samples_needed(p, target)` that returns the smallest k reaching the target. How many samples does a question solved 10 percent of the time need for 95 percent coverage?
5. **Hard: credit the result, not the call.** Toolformer compares the loss with the call and its result against the smaller of two losses: no call at all, and the call *without* its result. Write `strict_gain(model, q, answer)` implementing that comparison, and explain in the docstring what kind of useless call it rejects that the simpler gain of step 3 would keep.
