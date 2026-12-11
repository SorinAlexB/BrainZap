# Part 8: Deep learning core

This part builds neural networks from the neuron up. You start with the perceptron and multilayer perceptrons, derive backpropagation by hand, write a tiny autograd engine, and then switch to PyTorch. You study loss functions, activations and initialization, optimizers from SGD to Adam, normalization, regularization with dropout, weight decay and augmentation, and a chapter on training recipes and debugging.

## What you will be able to do

- Train a perceptron and explain why one layer cannot solve XOR.
- Count the parameters of an MLP and write its forward and backward pass by hand.
- Build a small reverse-mode autograd engine and check it against numerical gradients.
- Write idiomatic PyTorch training loops and avoid the common gradient and evaluation-mode mistakes.
- Pick loss functions, activations, initializations, optimizers, normalization and regularization and say why.
- Debug a model that will not train, starting with overfitting a tiny batch.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 8.1 | [The perceptron and artificial neurons](01-perceptron/README.md) | Core | ~60 min |
| 8.2 | [Multilayer perceptrons](02-multilayer-perceptron/README.md) | Core | ~60 min |
| 8.3 | [Backpropagation by hand](03-backpropagation-by-hand/README.md) | Core | ~90 min |
| 8.4 | [An autograd engine from scratch](04-autograd-from-scratch/README.md) | Core | ~90 min |
| 8.5 | [PyTorch essentials](05-pytorch-essentials/README.md) | Core | ~90 min |
| 8.6 | [Loss functions](06-loss-functions/README.md) | Core | ~75 min |
| 8.7 | [Activations and initialization](07-activations-and-initialization/README.md) | Core | ~75 min |
| 8.8 | [Optimizers: SGD, momentum, Adam](08-optimizers/README.md) | Core | ~80 min |
| 8.9 | [Batch norm and layer norm](09-normalization/README.md) | Core | ~75 min |
| 8.10 | [Regularization: dropout, weight decay, augmentation](10-regularization-for-deep-nets/README.md) | Core | ~75 min |
| 8.11 | [Training recipes and debugging](11-training-recipes-and-debugging/README.md) | Core | ~75 min |

Times are for a first careful read with the code; exercises take about as long again. All chapters are Core.

## Placement check

This part assumes Part 2 (matrices, chain rule, gradient descent), Part 3 (probability, cross-entropy) and Part 6 (regression, overfitting). If you have written a backward pass by hand and trained networks in PyTorch, take [placement.yaml](placement.yaml) (10 questions, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read 8.7 to 8.11 anyway if initialization variance, Adam's bias correction, the difference between batch and layer norm, or systematic debugging are new, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (12 questions covering the Core chapters) from memory. All chapters are Core, so one rule serves both the fast track and the whole part: with 10 or more right, go on to [Part 9: Architectures and generative models](../09-architectures/01-convolutional-networks/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 9: Architectures and generative models](../09-architectures/01-convolutional-networks/README.md) builds CNNs, RNNs, Transformers and generative models from these pieces, and every later deep-learning part assumes this one.
