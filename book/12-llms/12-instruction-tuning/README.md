# 12.12 Instruction tuning (SFT)

> Track: **Core** · Time: ~60 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [12.8 Pretraining and scaling laws](../08-pretraining-and-scaling-laws/README.md), [8.6 Loss functions](../../08-deep-learning-core/06-loss-functions/README.md)
>
> You will be able to: turn (instruction, response) pairs into training tensors with a prompt template, mask the prompt and padding out of the loss, fine-tune a small GPT to follow instructions, and measure it with exact match.

**Origin.** Fine-tuning a pretrained language model on many tasks phrased as natural-language instructions was named *instruction tuning* by Wei et al. (2022, FLAN). Ouyang et al. (2022, InstructGPT) made supervised fine-tuning on human-written demonstrations the first stage of the pipeline behind ChatGPT-style assistants ([references](#references)).

## Why this matters

A pretrained model continues text. Ask it "What is the capital of France?" and a plausible continuation is "What is the capital of Germany?", because lists of quiz questions are common on the web. Supervised fine-tuning (SFT) on examples of the form *instruction → good answer* teaches the model a format: where the user's text ends, that it should answer rather than continue, and when to stop. It is the step that turns a base model into something you can talk to, and it is the stage most teams actually run themselves: preference tuning ([12.14](../14-rlhf/README.md), [12.15](../15-dpo-and-preference-optimization/README.md)) usually starts from an SFT model.

## Intuition

SFT is ordinary next-token training with two changes.

1. **A template.** Every example is rendered into the same layout, so the model can learn where the answer starts:

   ```text
   task: reverse
   input: cabd
   output: dbac<eos>
   ```

   The `<eos>` (end-of-sequence) token teaches the model to stop. At inference time you render only the prompt, up to and including `output: `, and let the model write the rest.

2. **A loss mask.** We care about the answer, not about predicting the user's question. So the loss is computed only on the response tokens (and `<eos>`). The prompt tokens are still in the input, the model attends to them, but their targets are ignored.

| position | ... | `:` | ` ` | `d` | `b` | `a` | `c` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| input token | ... | `:` | ` ` | `d` | `b` | `a` | `c` |
| target (label) | ... | ` ` (ignored) | `d` | `b` | `a` | `c` | `<eos>` |

The first trained label is `d`, predicted from the whole prompt, and the last is `<eos>`, predicted after the final answer character.

## The idea, precisely

Let a training example be a token sequence s = (p₁…p_m, r₁…r_n) where p is the prompt (template plus instruction) and r is the response including `<eos>`. A causal language model with parameters θ gives P_θ(s_t | s_<t). SFT minimises the negative log-likelihood of the response given the prompt:

```text
L(θ) = − (1 / N) Σ_examples Σ_{t = 1..n} log P_θ(r_t | p, r_<t)
```

where N is the number of response tokens in the batch. Pretraining's loss is the same expression summed over *all* positions; SFT drops the prompt terms. In code we build `inputs = s[:-1]`, `labels = s[1:]` and overwrite the first m − 1 labels (those whose targets are prompt tokens) with −100. PyTorch's `cross_entropy` skips any position whose label equals `ignore_index`, which defaults to −100, and divides by the number of positions not skipped.

**Padding.** Examples have different lengths, so a batch is right-padded to the longest one. Padded inputs get a `<pad>` id and padded labels get −100, so padding contributes nothing to the loss. With a causal mask, real tokens never attend to later pad positions, so right-padding does not change their logits either. A test checks both facts.

**Is masking the prompt always better?** No. It is the common default, but the evidence is mixed: Shi et al. (2024) found that keeping the loss on instructions can help, especially when responses are short and data is small. Treat it as a hyperparameter. In this chapter's toy task the prompts are random letters that no model can predict, and masking clearly helps at a small training budget; with four times more steps (1,600, same seed) the gap closes: both models reach 0.955 overall in our one-thread run, though the unmasked one needs far more updates to get there. That is the Shi et al. effect in miniature: given enough steps, loss on the instructions does no harm.

**What SFT can and cannot do.** Zhou et al. (2023, LIMA) fine-tuned a 65B model on only 1,000 carefully chosen examples and got a strong assistant, which supports the view that SFT mostly teaches format and style while knowledge comes from pretraining. Fine-tuning can also erase abilities the model had (catastrophic forgetting), which is one reason to use small learning rates or parameter-efficient methods ([12.13 LoRA](../13-lora-and-peft/README.md)).

**Chat templates.** Real assistants use the same idea with role markers. ChatML, for example, wraps each turn as `<|im_start|>user ... <|im_end|>`. A multi-turn conversation is one sequence, and the loss is masked to the assistant turns only (exercise 2). Using a model with a template different from the one it was trained on is a common cause of bad output.

## Build it

The code is in [`src/sft.py`](src/sft.py) (data, masking, training, evaluation) and [`src/sft_gpt.py`](src/sft_gpt.py) (a 2-layer GPT, the same architecture as [12.7](../07-gpt-from-scratch/README.md)).

### Step 1: a synthetic instruction dataset

Four tasks on random strings of the letters a to h: `reverse`, `upper`, `sort`, and `first` (return the first letter). Synthetic data lets us check every answer exactly. The test set shares no (task, input) pair with the training set, so a correct answer cannot be memorised.

```python
import torch
from sft import (IGNORE, Example, SFTTokenizer, build_example, collate, exact_match_by_task,
                 format_prompt, make_splits, masked_lm_loss, respond, train_sft)
from sft_gpt import GPTConfig, TinyGPT

tok = SFTTokenizer()
train, test = make_splits(n_train=4000, n_test=200, seed=0)
print(tok.vocab_size, "tokens;", len(train), "train,", len(test), "test examples")
print(repr(format_prompt(train[0]) + train[0].output))
```

Expected output:

```text
39 tokens; 4000 train, 200 test examples
'task: upper\ninput: gfb\noutput: GFB'
```

### Step 2: inputs, labels, and the mask

```python
ex = Example("reverse", "cabd", "dbac")
inputs, labels = build_example(tok, ex)
shown = ["_" if l == IGNORE else tok.itos[l] for l in labels]
print(len(inputs), "inputs;", sum(l == IGNORE for l in labels), "masked labels")
print("".join(tok.itos[i] for i in inputs[-6:]), "->", shown[-6:])
```

Expected output:

```text
38 inputs; 33 masked labels
: dbac -> ['_', 'd', 'b', 'a', 'c', '<eos>']
```

The prompt has 34 characters, the response 4 plus `<eos>`: 39 tokens, so 38 inputs and 38 labels. The first 33 labels (targets inside the prompt) are masked, and the 5 response targets are trained.

### Step 3: padding, and proof that the mask works

Batch a short and a long example, then check that the loss equals a hand-written average over response tokens only.

```python
batch = [build_example(tok, Example("first", "abc", "a")),
         build_example(tok, Example("sort", "hgfedc", "cdefgh"))]
X, Y = collate(batch)
print("shapes", tuple(X.shape), "trained labels per row:", (Y != IGNORE).sum(1).tolist())

torch.manual_seed(0)
model = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=48))
logits = model(X)
logp = torch.log_softmax(logits, -1)
keep = Y != IGNORE
manual = -logp[keep].gather(1, Y[keep].unsqueeze(1)).mean()
print(f"cross_entropy {masked_lm_loss(logits, Y).item():.6f}  manual {manual.item():.6f}")
```

Expected output:

```text
shapes (2, 39) trained labels per row: [2, 7]
cross_entropy 3.975237  manual 3.975237
```

The two numbers agree to every printed digit (an untrained model scores near ln 39 ≈ 3.66, the loss of a uniform guess, and a little above it because random weights are not exactly uniform). The shorter row is padded from 32 to 39 tokens and its padding adds nothing.

### Step 4: fine-tune, with and without the mask

Train two identical models for 400 steps of 32 examples, one with the prompt masked and one with the loss on every token, then greedy-decode answers to the 200 unseen test prompts. This takes about 10 to 30 seconds.

```python
results = {}
for mask in (True, False):
    torch.manual_seed(0)
    m = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=48))
    train_sft(m, tok, train, steps=400, batch_size=32, lr=3e-3, mask_prompt=mask, seed=0)
    per_task = exact_match_by_task(m, tok, test)
    overall = sum(respond(m, tok, e) == e.output for e in test) / len(test)
    results[mask] = m
    print(f"mask_prompt={mask!s:5}  overall {overall:.2f} ", {t: round(a, 2) for t, a in per_task.items()})
sft_model = results[True]
```

Output on our machine (the exact accuracies can shift by a few points with your PyTorch build):

```text
mask_prompt=True   overall 0.86  {'first': 1.0, 'reverse': 0.98, 'sort': 0.6, 'upper': 0.86}
mask_prompt=False  overall 0.56  {'first': 1.0, 'reverse': 0.39, 'sort': 0.43, 'upper': 0.41}
```

Why masking wins here: a prompt is about 30 tokens and a response 2 to 7, so without the mask most of the gradient goes to predicting prompt characters, and the input letters are random, so that part of the loss can never go down. With the mask, every gradient step is about answering. `sort` is the hardest task for a 2-layer model and keeps improving with more steps.

### Step 5: talk to it

```python
for ex in [Example("reverse", "abcdef", "fedcba"), Example("upper", "gaffe", "GAFFE"),
           Example("first", "hag", "h")]:
    print(f"{ex.task:8} {ex.input:7} -> {respond(sft_model, tok, ex)!r}")
```

The model writes an answer and then emits `<eos>`, which `respond` uses to stop: the SFT model has learned both the task and the format. On our machine it prints `'fedcba'`, `'GAFFE'` and `'h'`, all correct; an occasional wrong letter is normal for a model this small.

## Use it

Hugging Face's TRL library wraps the same recipe in `SFTTrainer`: it applies the template, pads, and masks everything but the response with −100 (as of TRL 0.2x in 2025, `completion_only_loss` for prompt-completion data and `assistant_only_loss` for conversations; the option names have changed between versions). The core is exactly the loss we wrote. Here is our masked loss reproduced with nothing but PyTorch's built-in `reduction="sum"` and our own count, checked on the real batch:

```python
loss_sum = torch.nn.functional.cross_entropy(logits.flatten(0, 1), Y.flatten(), reduction="sum")
n_trained = (Y != IGNORE).sum()
print(f"{(loss_sum / n_trained).item():.6f}")
```

Expected output:

```text
3.975237
```

A full TRL run on a real model looks like this (optional, needs downloads):

```python
# no-run
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

data = load_dataset("trl-lib/tldr", split="train")              # "prompt" / "completion" pairs
trainer = SFTTrainer(model="Qwen/Qwen2.5-0.5B", train_dataset=data,
                     args=SFTConfig(output_dir="sft-out", completion_only_loss=True,
                                    learning_rate=2e-5, num_train_epochs=1))
trainer.train()
```

Note the learning rate: fine-tuning a pretrained model uses rates about 100 times smaller than our from-scratch toy (2e-5 here against 3e-3), because large steps destroy what pretraining learned.

## Common mistakes

- **Off-by-one in the mask.** Labels are shifted by one, so the number of masked labels is (prompt length − 1), not the prompt length. Mask one too many and the model never learns the first answer token; one too few and it is trained to predict the last prompt character. The test in this chapter checks the exact boundary.
- **Padding with a real token and no −100.** If padded labels are left as the pad id, the model is trained to predict padding, and the loss is dominated by short examples' padding. Mask padded labels.
- **Forgetting `<eos>` in the response.** The model then never learns to stop and rambles until `max_new_tokens`.
- **Template mismatch.** Training with one template and prompting with another (a missing newline, a different role tag) silently degrades output. Generate prompts with the same function you trained with.
- **Evaluating on training prompts.** Synthetic and scraped instruction sets often contain duplicates. Deduplicate test against train, as `make_splits` does, before reporting accuracy ([12.19](../19-evaluating-llms/README.md) covers contamination).

## Summary

- SFT is next-token training on (prompt, response) pairs rendered with a fixed template that ends the response with `<eos>`.
- Mask prompt and padding labels with −100; `cross_entropy` then averages over response tokens only. The number of masked labels is prompt length − 1.
- Masking the prompt is a common default, not a law: Shi et al. (2024) found loss on instructions can help in some regimes.
- SFT mainly teaches format and behaviour; knowledge comes from pretraining (LIMA's 1,000 examples).
- Evaluate with held-out prompts and exact match where answers are checkable.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Wei, J., Bosma, M., Zhao, V. Y., Guu, K., Yu, A. W., Lester, B., Du, N., Dai, A. M., Le, Q. V. (2022). Finetuned Language Models Are Zero-Shot Learners. *ICLR 2022*. https://arxiv.org/abs/2109.01652
- Ouyang, L., Wu, J., Jiang, X., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*. https://arxiv.org/abs/2203.02155
- Zhou, C., et al. (2023). LIMA: Less Is More for Alignment. *NeurIPS 2023*. https://arxiv.org/abs/2305.11206
- Shi, Z., et al. (2024). Instruction Tuning With Loss Over Instructions. https://arxiv.org/abs/2405.14394
- Taori, R., Gulrajani, I., Zhang, T., et al. (2023). Stanford Alpaca: An Instruction-following LLaMA model. https://github.com/tatsu-lab/stanford_alpaca
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Chapter 7, fine-tuning to follow instructions.
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 12, fine-tuning generation models.
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 7, finetuning.
- Hugging Face. TRL `SFTTrainer` documentation. https://huggingface.co/docs/trl/sft_trainer
