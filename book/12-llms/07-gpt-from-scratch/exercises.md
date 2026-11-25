# Exercises: 12.7 A GPT from scratch

Solutions are in [`solutions/gpt_solutions.py`](solutions/gpt_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: count parameters.** Derive the per-block count 12d² + 10d for `gpt_scratch.GPT` and write `gpt_param_formula(cfg)`, handling `tie_weights=False`. Use it for GPT-2 medium (24 layers, d = 1024, 16 heads, V = 50,257, context 1,024). How many parameters do the q, k, v biases of the original GPT-2 add?
2. **Easy: read a loss.** Write `perplexity_from_loss(loss)`. A run ends at validation loss 1.50 nats per character. What is the perplexity, and how many bits per character is that?
3. **Medium: use the fused kernel.** Write `sdpa_attention(attn, x)` that computes the output of a `CausalSelfAttention` module with `torch.nn.functional.scaled_dot_product_attention`, reusing the module's weights, and check it agrees with `attn(x)` to 1e-5.
4. **Medium: what the mask prevents.** Predict what happens to the training loss and to generated text if you delete the `masked_fill` line in `CausalSelfAttention`. Explain in terms of what position t can see. (Written answer; try it if you like, 200 steps are enough.)
5. **Hard: who needs positions?** Write `zero_positions(model)` that zeroes and freezes the position embeddings, and `last_position_changes_when_prefix_shuffled(model, idx)` that measures how much the last position's logits change when all earlier tokens are shuffled. Show that for a one-layer model without positions the change is 0 up to rounding, but for a two-layer model it is not. Explain why the causal mask leaks order information from the second layer on.
