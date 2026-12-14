# Cheatsheet: Part 12, Large language models

## Formulas (all symbols defined)
- **Language model**: P(x₁..x_T) = Π_t P(x_t | x_<t). Add-k smoothing (count + k)/(count(h) + kV). Cross-entropy H = −(1/T) Σ ln P(x_t | x_<t); perplexity = e^H; a uniform model has PPL = V. Initial loss about ln V.
- **BPE**: start with 256 byte tokens, merge the most frequent adjacent pair; GPT-2 has 50,257 ids.
- **MLM**: pick 15% of tokens; 80% [MASK], 10% random, 10% kept.
- **Classification head**: K·d + K parameters (K classes, width d).
- **Multiple-negatives ranking loss**: B × B cosine table divided by temperature T, row-wise cross-entropy; equals ln B for identical embeddings; gradient (softmax − identity)/(B·T).
- **GPT**: parameters ≈ n_layers · 12d² + V·d (GPT-2 small 124.4 million). Block: x + Attn(LN(x)), x + FF(LN(x)).
- **Compute**: C ≈ 6ND (N weights, D tokens). Kaplan exponents about 0.076, 0.095, 0.050; Hoffmann: about 20 tokens per parameter. L = E + A/N^α + B/D^β.
- **MoE**: balancing loss L = E·Σ f_i P_i (1 for uniform, E for collapse); capacity = ceil(cf · k · N / E).
- **Long context**: attention about 4n²d FLOPs per layer vs 24nd² for the rest (equal at n = 6d). RoPE rotates q, k pairs by p·θ_i, θ_i = b^(−2i/d). KV cache bytes = 2 · layers · kv_heads · head_dim · tokens · batch · bytes; GQA divides by h/kv_heads.
- **Sampling**: P ∝ exp(z/T); top-k, top-p, min-p.
- **LoRA**: h = W₀x + (α/r) B A x, A (r × d_in) random, B (d_out × r) zero; trainable parameters r(d_in + d_out).
- **Bradley-Terry**: P(y_w ≻ y_l) = σ(r(y_w) − r(y_l)). RLHF objective E[r] − β KL(π ‖ π_ref) maximised by π* ∝ π_ref · e^{r/β}. **PPO-RLHF**: per-token reward −β log(π/π_ref) with the reward-model score added at the last token; L_clip = −E[min(ρA, clip(ρ, 1 ± ε)A)], ρ = π/π_old. **DPO loss**: −log σ(β[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)]).
- **Self-consistency**: for two answers and odd n, majority accuracy is P(Binomial(n, p) > n/2); in general the vote converges to the most likely answer, right or wrong. **Distillation**: α·T²·KL(p_T ‖ q_T) + (1 − α)·CE(labels).
- **Inference**: time per token ≥ model bytes / memory bandwidth (batch 1); quantization s = max|w|/(2^(b−1) − 1), code = round(w/s), error ≤ s/2; speculative decoding accept with min(1, p(x)/q(x)), expected tokens per target pass (1 − α^(γ+1))/(1 − α).
- **pass@k** (unbiased) = 1 − C(n − c, k)/C(n, k). **pass^k** = p^k (all k attempts succeed) measures reliability rather than capability (13.13).

## Use X when
- Encoders (BERT) for understanding tasks (classification, tagging, retrieval); decoders (GPT) for generation.
- Fine-tuning encoders: small learning rates; discriminative rates and gradual unfreezing; mean pooling for frozen features.
- Embedding models: large batches or mined hard negatives for fine distinctions; evaluate with recall@k and MRR.
- Clean topics per document: BERTopic-style pipeline; mixed topics: LDA.
- Greedy/beam for one-right-answer tasks; top-p or min-p sampling for open-ended text.
- SFT for format and behaviour; LoRA (all linear layers) for cheap fine-tuning, QLoRA for 4-bit base; DPO instead of full RLHF when you have preference pairs; RLVR (checkable answers) with GRPO for reasoning.
- Long inputs: RoPE with position interpolation, sliding windows, GQA, FlashAttention.
- Compare models with different tokenizers by bits per character or byte.

## Pitfalls
- Longer n-gram contexts overfit; validation perplexity is U-shaped in n.
- Text unlike the training data costs more tokens per character. Mask prompt and padding labels with −100 in SFT.
- A learned reward model is a proxy: optimising too hard (low β) can raise its score while true quality stalls.
- DPO only constrains the difference of log-ratios: the chosen response's own probability can fall.
- Self-consistency fails when a systematic mistake is more likely than the right answer; a verifier helps only if its true positive rate exceeds its false positive rate.
- The plug-in pass@k is biased low. LLM judges have position, verbosity and self-preference biases. N-gram contamination checks trade false alarms against misses.
- "Lost in the middle" is a measured effect for particular models and tasks; do not generalise without testing.
- Scaling-law lines extrapolate only a short way; a floor cannot be fitted from a few points.
- Report intervals, not points; measure forgetting.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [12.1](../book/12-llms/01-language-modeling/README.md) | Language modeling from n-grams to neural nets | Core |
| [12.2](../book/12-llms/02-tokenization/README.md) | Tokenization and byte-pair encoding | Core |
| [12.3](../book/12-llms/03-encoder-models-bert/README.md) | Encoder models: BERT | Core |
| [12.4](../book/12-llms/04-fine-tuning-encoders/README.md) | Fine-tuning encoders for classification | Deep |
| [12.5](../book/12-llms/05-training-embedding-models/README.md) | Training embedding models with contrastive learning | Deep |
| [12.6](../book/12-llms/06-topic-modeling/README.md) | Text clustering and topic modeling | Deep |
| [12.7](../book/12-llms/07-gpt-from-scratch/README.md) | A GPT from scratch | Core |
| [12.8](../book/12-llms/08-pretraining-and-scaling-laws/README.md) | Pretraining and scaling laws | Core |
| [12.9](../book/12-llms/09-mixture-of-experts/README.md) | Mixture of experts | Deep |
| [12.10](../book/12-llms/10-long-context/README.md) | Long context and positional encodings | Deep |
| [12.11](../book/12-llms/11-decoding-and-sampling/README.md) | Decoding and sampling | Core |
| [12.12](../book/12-llms/12-instruction-tuning/README.md) | Instruction tuning (SFT) | Core |
| [12.13](../book/12-llms/13-lora-and-peft/README.md) | LoRA and parameter-efficient fine-tuning | Core |
| [12.14](../book/12-llms/14-rlhf/README.md) | RLHF: reward models and PPO for LLMs | Core |
| [12.15](../book/12-llms/15-dpo-and-preference-optimization/README.md) | DPO and preference optimization | Deep |
| [12.16](../book/12-llms/16-reasoning-models/README.md) | Reasoning models and test-time compute | Core |
| [12.17](../book/12-llms/17-distillation/README.md) | Knowledge distillation | Deep |
| [12.18](../book/12-llms/18-inference-optimization/README.md) | Inference: KV cache, quantization, speculative decoding | Core |
| [12.19](../book/12-llms/19-evaluating-llms/README.md) | Evaluating LLMs | Core |
| [12.20](../book/12-llms/20-capstone-fine-tune-a-small-llm/README.md) | Capstone: pretrain and fine-tune a small LLM | Core |

[Part README](../book/12-llms/README.md). Core = Fast track; Deep = Full track only.

