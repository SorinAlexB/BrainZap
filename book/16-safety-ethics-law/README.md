# Part 16: Safety, ethics, and law

This part is about what can go wrong with machine learning and what to do about it: adversarial examples and robustness, fairness criteria and their trade-offs, privacy and federated learning, mechanistic interpretability, alignment, and the regulation of AI including the EU AI Act. Three chapters are Core; three are Deep.

## What you will be able to do

- Craft and defend against adversarial examples, and evaluate robustness with adaptive attacks.
- Compute fairness metrics, state their definitions, and explain why they cannot all hold together.
- Describe how specification gaming and reward-model overoptimization arise in training.
- Read the Deep chapters on differential privacy, interpretability and regulation with the same vocabulary.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 16.1 | [Robustness and adversarial examples](01-robustness-and-adversarial-examples/README.md) | Core | ~75 min |
| 16.2 | [Fairness](02-fairness/README.md) | Core | ~75 min |
| 16.3 | [Privacy, differential privacy, federated learning](03-privacy-and-federated-learning/README.md) | Deep | ~80 min |
| 16.4 | [Mechanistic interpretability](04-mechanistic-interpretability/README.md) | Deep | ~80 min |
| 16.5 | [Alignment](05-alignment/README.md) | Core | ~70 min |
| 16.6 | [AI regulation and the EU AI Act](06-ai-regulation/README.md) | Deep | ~80 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (16.3, 16.4, 16.6); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 6 (evaluation metrics), Part 8 (gradients and training) and Part 12 (RLHF). If you have evaluated models for robustness and fairness and can explain reward hacking, take [placement.yaml](placement.yaml) (9 questions, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** read 16.1 and 16.2 for the measurement details anyway, because the exercises build the attacks and metrics, then take the checkpoint. The `why` of a missed question names the chapter that covers it.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (8 questions covering the Core chapters) from memory. With 7 or more right, go on to [Part 17: History, research, and careers](../17-history-research-careers/01-history-of-ai/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 17: History, research, and careers](../17-history-research-careers/01-history-of-ai/README.md) puts these concerns in the history of the field and in how to read research about them.
