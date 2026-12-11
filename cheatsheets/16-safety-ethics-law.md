# Cheatsheet: Part 16, Safety, ethics, and law

## Formulas (all symbols defined)
- **FGSM**: x_adv = clip(x + ε·sign(g)), where x is the input, y its label, L the loss, θ the model weights, g = ∇ₓL(θ, x, y) the input gradient and ε the ℓ∞ budget. It is the exact maximiser of the linearised loss over the ℓ∞ ball and raises it by ε‖g‖₁. **PGD**: repeated small signed steps from a random start, each followed by clipping to the ε-ball and to the pixel range. **Adversarial training** (Madry et al.): min over θ of E[ max over ‖δ‖∞ ≤ ε of L(θ, x + δ, y) ], where δ is the perturbation.
- **Fairness**: Ŷ is the decision, Y the true outcome, A the group, S the score. Demographic parity: equal P(Ŷ = 1 | A). Equalized odds: equal TPR = P(Ŷ = 1 | Y = 1, A) and FPR = P(Ŷ = 1 | Y = 0, A). Predictive parity: equal PPV = P(Y = 1 | Ŷ = 1, A). Calibration within groups: P(Y = 1 | S = s, A) = s. In every group FPR = p/(1 − p) · (1 − PPV)/PPV · TPR with p the base rate P(Y = 1 | A), so equal PPV and equal TPR force unequal FPR when base rates differ (Chouldechova 2017).
- **(ε, δ)-DP**: for neighbouring datasets D, D′ and every output set S, P[M(D) ∈ S] ≤ e^ε · P[M(D′) ∈ S] + δ. Laplace noise with scale Δ/ε gives ε-DP for ℓ₁ sensitivity Δ. Gaussian noise with σ ≥ Δ·√(2 ln(1.25/δ))/ε gives (ε, δ)-DP for ε < 1 (ℓ₂ sensitivity Δ; loose). An ε-DP membership attacker has advantage TPR − FPR ≤ tanh(ε/2). **DP-SGD**: clip each per-example gradient to ℓ₂ norm C, sum over a Poisson-sampled lot, add N(0, σ²C²) per coordinate, divide by the expected lot size; an RDP accountant (α = Rényi order, ε_α the RDP of the whole run) converts to ε = ε_α + ln(1/δ)/(α − 1), minimised over α. **FedAvg**: w = Σₖ (nₖ/n)·wₖ, the average of client weights wₖ weighted by client data sizes nₖ (n = Σ nₖ).
- **Bradley-Terry** reward loss −log σ(r(winner) − r(loser)), with σ the sigmoid. **KL-regularised RLHF**: maximise E[r(y)] − β·KL(π ‖ π_ref), with π the policy, π_ref the reference policy and β the penalty weight; the optimum is π(y) ∝ π_ref(y)·exp(r(y)/β).
- **Zero failures in n tests**: the 95% upper bound on the failure rate solves (1 − p)ⁿ = 0.05, about 3/n.
- **EU AI Act dates** (Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744, as of November 2026): prohibitions and AI literacy 2 Feb 2025; GPAI obligations 2 Aug 2025; Art. 50 transparency 2 Aug 2026; two new prohibitions 2 Dec 2026; Annex III high-risk 2 Dec 2027 (was 2 Aug 2026); Annex I high-risk 2 Aug 2028 (was 2 Aug 2027).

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
- Pseudonymised data is still personal data. Date-stamp anything about regulation; the AI Act (Regulation (EU) 2024/1689) entered into force 1 August 2024 and applies in stages from February 2025; the Digital Omnibus (Regulation (EU) 2026/1744, in force 27 July 2026) moved the high-risk dates to December 2027 and August 2028. Fines up to 7% or €35 million for prohibited practices.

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

