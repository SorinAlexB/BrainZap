# Exercises: 10.7 Multimodal models

Solutions are in [`solutions/multimodal_solutions.py`](solutions/multimodal_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the loss of a clueless model.** What value does the symmetric InfoNCE loss take when every entry of the similarity matrix is equal? Implement `random_init_loss(n)` and check it against `info_nce` with scale 0. Why can a randomly initialized model with a large scale and low-dimensional embeddings start *above* this value?
2. **Easy: the gradient.** Derive the gradient of the image-to-text half of the loss with respect to the logit matrix and implement `info_nce_logit_grad(logits)`. Check it with autograd. Which entries get the largest push when one wrong text looks very similar to an image?
3. **Medium: recall at k.** Write `recall_at_k(sim, k)`: the fraction of images whose matching text is among the k most similar. Check that k = 1 agrees with `recall_at_1` and that recall never decreases with k.
4. **Medium: a gate that starts closed.** Write `identity_at_init_and_gate_grad(layer, x, image_tokens)` returning the largest difference between the output and the input of a `GatedCrossAttention` layer, and the absolute gradient of a squared-output loss with respect to the gate. Explain why the attention weights have zero gradient at initialization and why training still starts.
5. **Hard: the sigmoid loss as binary cross-entropy.** Write `sigmoid_loss_bce(image_emb, text_emb, t, b)` using `binary_cross_entropy_with_logits` on the full N×N logit matrix with the identity as labels, and verify it equals `sigmoid_loss`. Explain why, unlike the softmax loss, no term needs the other pairs of the batch, and why a negative bias is a sensible starting point.
