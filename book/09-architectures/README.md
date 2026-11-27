# Part 9: Architectures and generative models

This part covers the major neural architectures and generative models. You start with convolutional networks and ResNets, move to recurrent networks and LSTMs, derive attention and write a Transformer from scratch, then study embeddings, autoencoders and VAEs. Diffusion models are Core; Deep chapters cover GANs, normalizing flows, flow matching, graph neural networks, state-space models, and a capstone in which you train a model from scratch. Nine chapters are Core, including diffusion models and the capstone; five are Deep.

## What you will be able to do

- Compute output shapes and parameter counts of convolutional layers, and explain residual connections.
- Explain why RNNs struggle with long dependencies and how LSTMs gate information.
- Derive scaled dot-product attention and implement a Transformer block with causal masking.
- Learn and use embeddings, and train autoencoders and a VAE with the reparameterization trick.
- Describe GANs, flows, diffusion and state-space models (Deep).

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 9.1 | [Convolutional neural networks](01-convolutional-networks/README.md) | Core | ~75 min |
| 9.2 | [Modern CNNs and residual networks](02-modern-cnns-and-resnets/README.md) | Core | ~70 min |
| 9.3 | [RNNs and LSTMs](03-rnns-and-lstms/README.md) | Core | ~80 min |
| 9.4 | [Attention](04-attention/README.md) | Core | ~75 min |
| 9.5 | [The Transformer from scratch](05-transformer-from-scratch/README.md) | Core | ~90 min |
| 9.6 | [Embeddings and representation learning](06-embeddings-and-representation-learning/README.md) | Core | ~75 min |
| 9.7 | [Autoencoders and VAEs](07-autoencoders-and-vaes/README.md) | Core | ~75 min |
| 9.8 | [Generative adversarial networks](08-gans/README.md) | Deep | ~75 min |
| 9.9 | [Normalizing flows](09-normalizing-flows/README.md) | Deep | ~75 min |
| 9.10 | [Diffusion models](10-diffusion-models/README.md) | Core | ~90 min |
| 9.11 | [Flow matching](11-flow-matching/README.md) | Deep | ~75 min |
| 9.12 | [Graph neural networks](12-graph-neural-networks/README.md) | Deep | ~80 min |
| 9.13 | [State-space models and Mamba](13-state-space-models/README.md) | Deep | ~80 min |
| 9.14 | [Capstone: train a model from scratch](14-capstone-train-from-scratch/README.md) | Core | ~75 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (9.8, 9.9, 9.11, 9.12, 9.13); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 8 (MLPs, backpropagation, PyTorch, optimizers, normalization). If you have written attention and a Transformer block and trained a VAE, take [placement.yaml](placement.yaml) (10 questions, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read 9.1 and 9.3 if convolution shapes or recurrent gating are new, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (12 questions covering the Core chapters) from memory. With 10 or more right, go on to [Part 10: Applied domains: vision, language, speech](../10-applied-domains/01-image-classification-and-transfer/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 10](../10-applied-domains/01-image-classification-and-transfer/README.md) applies these architectures to vision and language and [Part 12](../12-llms/01-language-modeling/README.md) scales the Transformer into large language models.
