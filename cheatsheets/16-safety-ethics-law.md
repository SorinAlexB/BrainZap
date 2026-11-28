# Cheatsheet: Part 16, Safety, ethics, and law

## Formulas (all symbols defined)
- **FGSM**: x + ε·sign(∇ₓL), the exact maximiser of the linearised loss over the ℓ∞ ball; it raises the linearised loss by ε‖∇ₓL‖₁. **PGD**: repeated small signed steps with a random start, clipping to the ε-ball and pixel range. **Adversarial training**: min over θ of the max over δ of the loss.
- **Fairness**: demographic parity (selection rates), equalized odds (TPR and FPR), predictive parity (PPV), calibration within groups. FPR = p/(1 − p) · (1 − PPV)/PPV · TPR in every group (p = base rate); with different base rates, equal PPV and equal TPR force unequal FPR (Chouldechova 2017).
- **(ε, δ)-DP**: for neighbouring datasets, every output set has probability ratio at most e^ε, up to an additive δ. Laplace noise with scale Δ/ε gives ε-DP for L1 sensitivity Δ. ε bounds attacker advantage by tanh(ε/2) in the worst case. **DP-SGD**: per-example clipping to norm C, sum, Gaussian noise σC, Poisson sampling, RDP accountant.
- **Bradley-Terry** reward loss −log σ(r(winner) − r(loser)); RLHF optimum π_ref(y)·exp(r(y)/β), normalised.
- **Zero failures in n tests**: 95% upper bound on the failure rate is about 3/n.

## Use X when
- Report robust accuracy against the strongest attack you can run (an upper bound); adversarial training as the most reliable empirical defence.
- Fairness: measure all criteria honestly and make the trade-off visible; reweighing (before), constrained optimisation (during), group thresholds (after).
- Privacy: DP for a guarantee against any attacker (preserved by post-processing); federated averaging replaces data sharing with weight sharing, but needs secure aggregation and DP to be private.
- Interpretability: direct logit attribution (exact in attention-only models without layer norm); activation patching for causal claims (denoising tests sufficiency, noising necessity); sparse autoencoders for superposed features.
- Alignment: evaluations to bound behaviour on a test distribution; Constitutional AI to replace much human harmlessness labelling.
- Regulation: classify the system by use (prohibited, high-risk, transparency-only, minimal-risk), check GDPR whenever training data is personal data.

## Pitfalls
- Robust accuracy protects mainly at the radius trained for; adversarial training costs time and often clean accuracy.
- Leaving out the protected attribute does not make a model group-blind; proxies carry the information. Which fairness criterion applies is a value and legal decision.
- Privacy costs accuracy, more on small datasets. The classic Gaussian σ rule is valid only for ε < 1 and is loose.
- Probes and the logit lens do not show use. Features are directions, not neurons.
- Goodhart's law: a proxy optimised hard becomes a worse measure. Scalable oversight methods (debate, amplification, weak-to-strong) are research directions, not solutions.
- Pseudonymised data is still personal data. Date-stamp anything about regulation; the AI Act (Regulation (EU) 2024/1689) entered into force 1 August 2024 and applies in stages from February 2025. Fines up to 7% or €35 million for prohibited practices.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [16.1](../book/16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md) | Robustness and adversarial examples | Core |
| [16.2](../book/16-safety-ethics-law/02-fairness/README.md) | Fairness | Core |
| [16.3](../book/16-safety-ethics-law/03-privacy-and-federated-learning/README.md) | Privacy, differential privacy, federated learning | Deep |
| [16.4](../book/16-safety-ethics-law/04-mechanistic-interpretability/README.md) | Mechanistic interpretability | Deep |
| [16.5](../book/16-safety-ethics-law/05-alignment/README.md) | Alignment | Core |
| [16.6](../book/16-safety-ethics-law/06-ai-regulation/README.md) | AI regulation and the EU AI Act | Deep |

[Part README](../book/16-safety-ethics-law/README.md). Core = Fast track; Deep = Full track only.

