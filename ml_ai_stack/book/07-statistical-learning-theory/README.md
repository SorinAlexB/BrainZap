# Part 7: Statistical learning theory and probabilistic models

This part explains why learning from finite data can work and builds the probabilistic models behind much of modern ML. Deep chapters cover PAC learning, VC dimension and generalization bounds, kernels and RKHS, probabilistic graphical models, hidden Markov models, Gaussian processes, MCMC, variational inference, Bayesian linear regression, and probabilistic PCA with factor analysis. The one Core chapter is EM and Gaussian mixtures, which introduces latent-variable models and is the stepping stone to the variational autoencoder in Part 9.

## What you will be able to do

- Fit a Gaussian mixture with EM and explain each step as a lower-bound maximization.
- State what PAC learning and the VC dimension promise, and what they do not (Deep).
- Use kernels to get non-linear models from linear ones (Deep).
- Do inference in graphical models, HMMs and Gaussian processes, and sample with MCMC or approximate with variational inference (Deep).
- Derive the posterior, predictive distribution and evidence of Bayesian linear regression, and fit probabilistic PCA and factor analysis with the closed form or EM (Deep).

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 7.1 | [PAC learning](01-pac-learning/README.md) | Deep | ~75 min |
| 7.2 | [VC dimension and generalization bounds](02-vc-dimension-and-generalization/README.md) | Deep | ~80 min |
| 7.3 | [Kernels and RKHS](03-kernels-and-rkhs/README.md) | Deep | ~80 min |
| 7.4 | [Probabilistic graphical models](04-probabilistic-graphical-models/README.md) | Deep | ~80 min |
| 7.5 | [EM and Gaussian mixture models](05-em-and-gaussian-mixtures/README.md) | Core | ~75 min |
| 7.6 | [Hidden Markov models](06-hidden-markov-models/README.md) | Deep | ~80 min |
| 7.7 | [Gaussian processes](07-gaussian-processes/README.md) | Deep | ~85 min |
| 7.8 | [Markov chain Monte Carlo](08-mcmc/README.md) | Deep | ~90 min |
| 7.9 | [Variational inference](09-variational-inference/README.md) | Deep | ~80 min |
| 7.10 | [Bayesian linear regression](10-bayesian-linear-regression/README.md) | Deep | ~80 min |
| 7.11 | [Probabilistic PCA and factor analysis](11-probabilistic-pca/README.md) | Deep | ~85 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (7.1, 7.2, 7.3, 7.4, 7.6, 7.7, 7.8, 7.9, 7.10, 7.11); nothing in a Core chapter depends on them. Chapters 7.10 and 7.11 were appended after 7.9 so existing numbers and links are unchanged.

## Placement check

This part assumes Part 2 (linear algebra, calculus), Part 3 (probability, MLE, Bayes, KL) and Part 6 (bias, variance, regularization); those are prerequisites, not tested here. Take [placement.yaml](placement.yaml) (12 questions about Part 7 itself, no preparation, answers are 0-based indexes) before reading:

- **10 or more right, including at least 3 of the 4 EM questions:** you may skip the Core chapter 7.5, read only the Deep chapters whose questions you missed (each `why` names its chapter), then take the checkpoint.
- **Fewer than 10, or fewer than 3 of the 4 EM questions:** read the part, starting with 7.5. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (18 questions, 8 on the Core chapter 7.5 and 10 marked "(Deep track)", one per Deep chapter) from memory.

- **Fast track:** 7 of the 8 Core questions is a pass; go on to [Part 8: Deep learning core](../08-deep-learning-core/01-perceptron/README.md).
- **Full track:** pass the Core questions and also get at least 8 of the 10 Deep-track questions.

Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[9.7 (autoencoders and VAEs)](../09-architectures/07-autoencoders-and-vaes/README.md) uses the lower-bound idea of EM and variational inference, and diffusion models in 9.10 build on both.
