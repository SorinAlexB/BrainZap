# Exercises: 8.3 Backpropagation by hand

Solutions are in [`solutions/backprop_solutions.py`](solutions/backprop_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: the other label.** Redo the worked example with the same input and weights but label y = 0. By hand, compute dL/dz₂, dL/dw₂ and dL/dW₁ (four decimals). Then write `tiny_grads_for_label(y)` that returns the gradient dict for any label, and confirm your hand numbers. Which gradients change sign, and why?
2. **Easy: why cross-entropy and not squared error?** For a sigmoid output with squared error L = ½(ŷ − y)², show that dL/dz = (ŷ − y)·ŷ(1 − ŷ). Write `sigmoid_mse_dz(z, y)` and `sigmoid_bce_dz(z, y)`. Evaluate both at z = −10 with y = 1 (a confident, wrong prediction) and explain which one learns faster from this mistake.
3. **Medium: add weight decay.** The regularised loss is L + (λ/2)(‖W₁‖² + ‖W₂‖²), with biases not penalised. Write `backward_l2(params, cache, lam, activation)` that returns its gradients, and check it against finite differences.
4. **Medium: a third layer.** Write `forward3(params, X, y)` and `backward3(params, cache)` for X → ReLU → ReLU → softmax with weights W1, b1, W2, b2, W3, b3 and the mean cross-entropy loss. Check every gradient against `torch.autograd`.
5. **Hard: a branch in the graph.** A residual block computes H₂ = relu(H₁ W + b) + H₁, so H₁ feeds two places. Write `residual_block_backward(H1, W, b, dH2)` that returns (dH1, dW, db) given the upstream gradient dH2. Explain why dH1 contains dH2 itself, and what that means for very deep stacks of such blocks. Check it against `torch.autograd`.
