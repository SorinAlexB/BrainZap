# Exercises: 10.3 Vision Transformers and CLIP

Solutions are in [`solutions/vit_clip_solutions.py`](solutions/vit_clip_solutions.py) and are checked by the tests.

1. **Easy: the cost of smaller patches.** Write `num_tokens(h, w, patch, cls=True)`. How many tokens does a 224×224 image give with patch size 16 and with patch size 8? By roughly what factor does the attention cost per layer grow?
2. **Medium: what position embeddings are for.** Write `vit_cls_without_positions(vit, images, perm=None)` that runs a TinyViT *without* adding position embeddings and optionally permutes the patch tokens first. Show that the [CLS] output is unchanged by any permutation. What does that tell you a ViT without position embeddings cannot see?
3. **Medium: a humbling baseline.** Write `pixel_logreg_accuracy(x_train, y_train, x_test, y_test)` that fits logistic regression on raw pixels. Compare it with the TinyViT of Step 3 on the same split, and explain the result in terms of inductive bias and dataset size.
4. **Hard: retrieval metrics.** Write `recall_at_k(sim, labels_q, labels_db, k)`: for each query row of a similarity matrix, is an item with the same label among the top k? Use it on the TinyCLIP image embeddings (test images as queries, training images as the database) for k = 1 and 5.
5. **Hard: a sigmoid alternative to InfoNCE.** SigLIP ([Zhai et al. 2023](https://arxiv.org/abs/2303.15343)) replaces the softmax over the batch with an independent logistic loss for every (image, text) pair: L = −(1/N) Σ_ij log σ(z_ij (s·u_iᵀv_j + b)), with z_ij = +1 on the diagonal and −1 elsewhere. Implement `siglip_loss` and a loop reference, and test that they agree. Why does this loss not need the whole batch's similarities to normalise each row, and why does that help when the batch is split across many devices?

For exercise 5: each pair's term depends only on that pair's logit, so there is no row or column normalisation; devices can compute their blocks of the N×N matrix independently and sum, instead of gathering all embeddings to compute a softmax over full rows.
