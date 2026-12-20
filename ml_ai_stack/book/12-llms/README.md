# Part 12: Large language models

This part builds large language models from the ground up: language modeling and perplexity, tokenization with byte-pair encoding, encoder models such as BERT, a GPT written from scratch, pretraining and scaling laws, decoding, and then the stages that turn a base model into an assistant: instruction tuning, LoRA, RLHF, preference optimization and reasoning models. It ends with distillation, fast inference with KV caches and quantization, evaluation, and a capstone in which you pretrain and fine-tune a small model. Chapters on model merging, dataset engineering and fine-tuning in practice (when to fine-tune, what it costs in memory, and how to avoid forgetting) follow. Fifteen chapters are Core; ten are Deep.

## What you will be able to do

- Compute cross-entropy and perplexity, and explain why n-gram models overfit and neural models do not.
- Train a byte-pair-encoding tokenizer and explain why tokenization changes cost and behavior.
- Write a GPT, count its parameters, estimate training compute with C = 6ND, and read a scaling-law plot.
- Choose and implement decoding rules: temperature, top-k, top-p, min-p and beam search.
- Fine-tune with SFT and LoRA, explain the RLHF objective, and say what test-time compute buys a reasoning model.
- Decide between prompting, retrieval and fine-tuning, budget the memory of a fine-tune, and reduce catastrophic forgetting with replay.
- Estimate inference cost from KV-cache size and quantization, and evaluate a model without fooling yourself.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 12.1 | [Language modeling from n-grams to neural nets](01-language-modeling/README.md) | Core | ~75 min |
| 12.2 | [Tokenization and byte-pair encoding](02-tokenization/README.md) | Core | ~70 min |
| 12.3 | [Encoder models: BERT](03-encoder-models-bert/README.md) | Core | ~75 min |
| 12.4 | [Fine-tuning encoders for classification](04-fine-tuning-encoders/README.md) | Deep | ~80 min |
| 12.5 | [Training embedding models with contrastive learning](05-training-embedding-models/README.md) | Deep | ~80 min |
| 12.6 | [Text clustering and topic modeling](06-topic-modeling/README.md) | Deep | ~80 min |
| 12.7 | [A GPT from scratch](07-gpt-from-scratch/README.md) | Core | ~90 min |
| 12.8 | [Pretraining and scaling laws](08-pretraining-and-scaling-laws/README.md) | Core | ~75 min |
| 12.9 | [Mixture of experts](09-mixture-of-experts/README.md) | Deep | ~80 min |
| 12.10 | [Long context and positional encodings](10-long-context/README.md) | Deep | ~80 min |
| 12.11 | [Decoding and sampling](11-decoding-and-sampling/README.md) | Core | ~60 min |
| 12.12 | [Instruction tuning (SFT)](12-instruction-tuning/README.md) | Core | ~60 min |
| 12.13 | [LoRA and parameter-efficient fine-tuning](13-lora-and-peft/README.md) | Core | ~60 min |
| 12.14 | [RLHF: reward models and PPO for LLMs](14-rlhf/README.md) | Core | ~75 min |
| 12.15 | [DPO and preference optimization](15-dpo-and-preference-optimization/README.md) | Deep | ~80 min |
| 12.16 | [Reasoning models and test-time compute](16-reasoning-models/README.md) | Core | ~75 min |
| 12.17 | [Knowledge distillation](17-distillation/README.md) | Deep | ~80 min |
| 12.18 | [Inference: KV cache, quantization, speculative decoding](18-inference-optimization/README.md) | Core | ~75 min |
| 12.19 | [Evaluating LLMs](19-evaluating-llms/README.md) | Core | ~75 min |
| 12.20 | [Capstone: pretrain and fine-tune a small LLM](20-capstone-fine-tune-a-small-llm/README.md) | Core | ~90 min |
| 12.21 | [Token classification and named-entity recognition](21-token-classification-and-ner/README.md) | Deep | ~80 min |
| 12.22 | [Embedding models with little or no labelled data](22-embeddings-with-little-labelled-data/README.md) | Deep | ~90 min |
| 12.23 | [Model merging](23-model-merging/README.md) | Deep | ~75 min |
| 12.24 | [Dataset engineering for fine-tuning](24-dataset-engineering/README.md) | Core | ~100 min |
| 12.25 | [Fine-tuning in practice: when, what it costs, and how](25-fine-tuning-in-practice/README.md) | Core | ~80 min |

Times are for a first careful read with the code; exercises take about as long again. On the Fast track, skip the Deep chapters (12.4, 12.5, 12.6, 12.9, 12.10, 12.15, 12.17, 12.21, 12.22, 12.23); nothing in a Core chapter depends on them.

## Placement check

This part assumes Part 9 (attention and the Transformer) and Part 8 (loss functions, optimizers, PyTorch). If you have already trained or fine-tuned language models, take [placement.yaml](placement.yaml) (10 questions on this part's Core content, no preparation, answers are 0-based indexes) before reading:

- **8 or more right:** skim the chapters named in the `why` of the questions you missed, then take the checkpoint.
- **Fewer than 8:** read the part. The `why` of each question you missed names the chapter to review first.

## Checkpoint

When you finish the part, take [checkpoint.yaml](checkpoint.yaml) (26 questions: 16 on the Core chapters and 10 on the Deep chapters, marked "(Deep track)") from memory. There are two pass rules:

- **Fast track** (you skipped the Deep chapters): 14 or more right out of the 16 non-Deep questions.
- **Whole part** (you read every chapter): 23 or more right out of all 26.

With either, go on to [Part 13: LLM and agent engineering](../13-llm-and-agent-engineering/01-prompting/README.md). Otherwise, reread the chapters named in the `why` of the questions you missed.

## After this part

[Part 13: LLM and agent engineering](../13-llm-and-agent-engineering/01-prompting/README.md) builds applications on models like these, [Part 14](../14-ml-production/01-reproducibility/README.md) deploys them, and [Part 16](../16-safety-ethics-law/01-robustness-and-adversarial-examples/README.md) asks how to make them safe.
