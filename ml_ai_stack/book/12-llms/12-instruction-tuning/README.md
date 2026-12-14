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
torch.set_num_threads(1)   # one thread keeps the trained numbers identical across machines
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

### Step 3b: a collate function for real tokenizers

Our toy tokenizer has a dedicated `<pad>` token. Many real base tokenizers do not: GPT-2's vocabulary has only the end-of-text token, so batches are padded with that same id. This works because padded labels are ignored anyway, but it creates a trap in the labels.

- **Keep the first EOS.** The `<eos>` that ends a response is a real training target: it is how the model learns to stop. Padding positions come after it and must be ignored. A tempting shortcut, "set every label equal to the pad id to −100", also erases that first `<eos>`, so the model never learns to stop and talks until the length limit.
- **Truncation.** A maximum length caps memory (the book's `allowed_max_length`), but a row cut inside its response loses the answer's end and its `<eos>` along with it. Count how many rows are affected before choosing the limit.
- **Padding cost.** Padding every row to the longest example of the dataset wastes compute on pad tokens. Padding each batch to its own longest row (dynamic padding) saves some; sorting or bucketing rows by length before batching saves most.

PyTorch's `DataLoader` accepts a `collate_fn` that turns a list of examples into a batch. Its extra arguments (pad id, ignore index, maximum length) are bound with `functools.partial`. `collate` in `src/sft.py` takes them as keyword arguments; with the defaults it is the function of Step 3.

```python
import functools
from torch.utils.data import DataLoader
from sft import EOS, collate, count_truncated_eos, pad_tokens, stops_within_budget

built = [build_example(tok, e) for e in train]
loader = DataLoader(built[:8], batch_size=4, shuffle=False, collate_fn=functools.partial(collate, pad_id=EOS))
Xb, Yb = next(iter(loader))
print("batch shape:", tuple(Xb.shape))
for i in (0, 1):
    print(f"row {i} inputs, last 6:", Xb[i, -6:].tolist(), " labels, last 6:", Yb[i, -6:].tolist())

lengths = [len(x) for x, _ in built]
print(f"row lengths: {min(lengths)} to {max(lengths)}, real tokens {sum(lengths):,}")
for strategy in ("global", "batch", "sorted"):
    print(f"{strategy:>6} padding wastes {pad_tokens(lengths, 32, strategy):>6,} pad tokens")
for limit in (44, 40, 36):
    print(f"max_length {limit}: {count_truncated_eos(built, limit):>4} of {len(built)} rows lose their <eos>")
```

Expected output:

```text
batch shape: (4, 39)
row 0 inputs, last 6: [6, 1, 1, 1, 1, 1]  labels, last 6: [1, -100, -100, -100, -100, -100]
row 1 inputs, last 6: [7, 8, 8, 1, 1, 1]  labels, last 6: [8, 8, 1, -100, -100, -100]
row lengths: 32 to 42, real tokens 145,513
global padding wastes 22,487 pad tokens
 batch padding wastes 21,335 pad tokens
sorted padding wastes    183 pad tokens
max_length 44:    0 of 4000 rows lose their <eos>
max_length 40:  263 of 4000 rows lose their <eos>
max_length 36: 1757 of 4000 rows lose their <eos>
```

Row 0 is a one-letter answer: its last real label is `<eos>` (id 1), and everything after it is ignored (−100) although the inputs there are the pad id, which is also 1. A max length of 44 cuts nothing (the longest example has 42 inputs); 40 truncates 263 rows. Dynamic padding barely helps here because rows have similar lengths and batches are random; sorting by length removes almost all padding. Now train two identical models with pad = `<eos>`: (a) keeps the first `<eos>` label, (b) masks every label equal to the pad id. We measure whether greedy decoding stops within 10 new tokens, and exact match.

```python
stats = {}
for name, kw in [("(a) first EOS kept", {}), ("(b) every EOS label masked", {"mask_label_ids": (EOS,)})]:
    torch.manual_seed(0)
    m = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=48))
    train_sft(m, tok, train, steps=400, batch_size=32, lr=3e-3, seed=0, collate_fn=functools.partial(collate, pad_id=EOS, **kw))
    stats[name] = (stops_within_budget(m, tok, test), sum(respond(m, tok, e) == e.output for e in test) / len(test),
                   respond(m, tok, Example("reverse", "abcdef", "fedcba")))
for name, (stop, em, sample) in stats.items():
    print(f"{name:<28} stops within 10 tokens {stop:.2f}  exact match {em:.2f}  reverse abcdef -> {sample!r}")
```

Expected output:

```text
(a) first EOS kept           stops within 10 tokens 1.00  exact match 0.86  reverse abcdef -> 'fedcba'
(b) every EOS label masked   stops within 10 tokens 0.00  exact match 0.00  reverse abcdef -> 'fabababdef'
```

With the first `<eos>` kept, every generation stops and the model is as accurate as with a separate pad token (0.86 in Step 4). With all `<eos>` labels masked, the model never produces `<eos>`: no generation stops, and in this run the text after the right letters is garbage (the output shown), so exact match is 0. This is the failure to look for when a fine-tuned model "rambles on": check whether the label for `<eos>` survives the collate function.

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

### Step 6: where hallucination comes from

A hallucination is a fluent answer that is not supported by the facts. Instruction tuning can make it worse, and the mechanism is easy to build. Suppose pretraining taught the model some facts (set A) and not others (set B). If SFT then trains the model to answer questions about B correctly, the model cannot be answering from knowledge it lacks. What it can learn is the *behaviour*: always answer, with a confident letter, whatever the name. On a question outside everything (set C) that behaviour gives a confident wrong answer. Gekhman et al. (2024) measured this effect in large models: fine-tuning on examples with answers the model did not already know made it hallucinate more.

The fact world is in [`src/hallucination_sft.py`](src/hallucination_sft.py): 40 random four-letter names for each of A, B and C, each with one true answer letter. The base model reads statements ("fact abcd is e") about A only. We then SFT two copies in the Q&A format of Step 1. One recipe *forces* answers: A and B are answered with their true letters. The other *abstains*: A is answered truthfully and B with "idk".

```python
import copy
from hallucination_sft import (make_fact_world, outcome_rates, sft, sft_set, snowball_rates,
                               train_base, two_step_set)

world = make_fact_world(40, seed=0)
base = train_base(tok, world, steps=600)
for recipe in ("force", "abstain"):
    m = sft(copy.deepcopy(base), tok, sft_set(world, recipe), steps=300)
    for label, facts in [("A (known)", world.known), ("B (unknown)", world.unknown), ("C (held out)", world.held_out)]:
        r = outcome_rates(m, tok, facts)
        print(f"{recipe:<8} {label:<13} correct {r['correct']:.2f}  idk {r['idk']:.2f}  confident wrong {r['confident_wrong']:.2f}")
```

```text
force    A (known)     correct 1.00  idk 0.00  confident wrong 0.00
force    B (unknown)   correct 1.00  idk 0.00  confident wrong 0.00
force    C (held out)  correct 0.25  idk 0.00  confident wrong 0.75
abstain  A (known)     correct 1.00  idk 0.00  confident wrong 0.00
abstain  B (unknown)   correct 0.00  idk 1.00  confident wrong 0.00
abstain  C (held out)  correct 0.05  idk 0.55  confident wrong 0.40
```

Both recipes reach perfect scores on the facts they were trained on. On the held-out facts C, the forcing recipe never says "idk" and is confidently wrong on three questions out of four (a blind guess among eight letters is wrong 7 times in 8; this run happened to get a quarter right). The abstaining recipe is still wrong on a good share of C, because a model this small only partly separates "a name I have read" from "a name I have not", but it says "idk" on more than half of them. The direction is the point: training on answers the model cannot ground teaches answering, and teaching it to decline on unknowns is what the data has to contain. The practical rule for SFT data is to build it from questions the base model can already answer, and to add "I don't know" examples for those it cannot.

A second mechanism explains why one wrong claim spreads. A language model conditions every token on all previous ones, including its own. Once a wrong token is in the context, the most likely continuation is the one that is consistent with it. Zhang et al. (2023) call this *snowballing*: the model commits to an early error and then defends it. To see it in the toy, let each answer have two tokens: the true letter and then a code letter that is a fixed function of the first (a shift by 3 in a to h). Train on the known and unknown facts, then force a wrong first token and look at the second.

```python
m2 = sft(copy.deepcopy(base), tok, two_step_set({**world.known, **world.unknown}), steps=300)
for k, v in snowball_rates(m2, tok, world.known).items():
    print(f"{k:<34}{v:.2f}")
```

```text
second_correct_clean              1.00
second_follows_wrong_prefix       1.00
second_correct_after_injection    0.00
```

With the true first token the second one is always right. With a wrong first token injected, the second token is *never* the right one for the real fact, and always the one that is consistent with the injected letter: the error is not corrected, it is built upon. Real models are not this clean, but this is the mechanism proposed for why a long answer that starts with a wrong claim tends to keep going wrong; a model that can say "wait" or check a source before committing is less exposed ([12.16](../16-reasoning-models/README.md), [13.4](../../13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)). The two ideas fit together: the first experiment shows the model learning to answer without knowing, the second shows what happens to the text after a wrong answer is already written.

### Step 7: prompt-loss weights and format pitfalls

Step 4 compared two extremes: no loss on the prompt, and full loss on it. Between them sits a weight w on the prompt tokens. [`src/prompt_weight_sft.py`](src/prompt_weight_sft.py) generalises the mask: the loss is `sum(w_i * ce_i) / sum(w_i)`, where w_i is w for a prompt target, 1 for a response target and 0 for padding. At w = 0 this is exactly the masked loss of Step 3, and at w = 1 the plain loss over all real tokens. Some SFT libraries expose this as a "prompt loss weight", on the argument that a little loss on the prompt keeps the model from forgetting how to read it. Train three models (the w = 0 and w = 1 rows reproduce Step 4 up to a point of accuracy, because the padding labels differ) and score the same 200 test prompts, once with the training template and once with the final space of the template removed.

```python
from prompt_weight_sft import (exact_match_with_template, template_no_trailing_space, train_weighted)
from sft import format_prompt

for w in (0.0, 0.1, 1.0):
    torch.manual_seed(0)
    m = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=48))
    train_weighted(m, tok, train, prompt_weight=w, steps=400)
    same = exact_match_with_template(m, tok, test, format_prompt)
    off = exact_match_with_template(m, tok, test, template_no_trailing_space)
    print(f"prompt weight {w:<4} exact match {same:.3f}   with a template that lost its trailing space {off:.3f}")
```

```text
prompt weight 0.0  exact match 0.865   with a template that lost its trailing space 0.235
prompt weight 0.1  exact match 0.860   with a template that lost its trailing space 0.000
prompt weight 1.0  exact match 0.565   with a template that lost its trailing space 0.000
```

Two findings. First, a weight of 0.1 costs nothing here but buys nothing either: with random letters in the prompt there is no useful signal in it, and a weight of 1 spends most of the gradient on it and drops accuracy by a third. Whether a small weight helps depends on the data; check with a dev set rather than assuming. Second, the one-character change in the template is a disaster: the model was never trained on what follows `output:` without a space, because the space belonged to the masked prompt. The score collapses to near zero for models trained with a non-zero prompt weight, and to a quarter for the masked model. The rule is to build training prompts and inference prompts with the same function, down to whitespace, and to test the exact string your serving code sends. Token boundaries make this worse for real tokenizers: " is" and "is" are different tokens.

One more format step turns a few-shot prompt into a finetuning dataset. A prompt with k worked examples teaches the format in context at the price of those tokens on every request. After finetuning on the examples, the model needs only the query:

```python
from prompt_weight_sft import few_shot_prompt, prompt_tokens
from sft import Example

query = Example("sort", "hgfedc", "cdefgh")
shots = train[:4]
for k in (0, 2, 4):
    print(f"{k} shots: {prompt_tokens(tok, few_shot_prompt(shots[:k], query)):>4} prompt tokens per request")
print("tokens saved over 1,000 requests with 4 shots:",
      1000 * (prompt_tokens(tok, few_shot_prompt(shots, query)) - prompt_tokens(tok, few_shot_prompt([], query))))
```

```text
0 shots:   33 prompt tokens per request
2 shots:  107 prompt tokens per request
4 shots:  186 prompt tokens per request
tokens saved over 1,000 requests with 4 shots: 153000
```

The finetuned model's prompt is the zero-shot one. The saving is largest for long prompts and high traffic, and the price is a finetuning run, plus the need to redo it when the format changes ([13.1](../../13-llm-and-agent-engineering/01-prompting/README.md) covers the few-shot side).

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
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Sections 7.3 and 7.4 (batching with a custom collate function, padding with the end-of-text token, masking the padded targets, truncation to an allowed maximum length).
- PyTorch documentation: `torch.utils.data.DataLoader`, the `collate_fn` argument. https://pytorch.org/docs/stable/data.html
- Gekhman, Z., Yona, G., Aharoni, R., et al. (2024). Does fine-tuning LLMs on new knowledge encourage hallucinations? *EMNLP 2024*. https://arxiv.org/abs/2405.05904
- Zhang, M., Press, O., Merrill, W., Liu, A., Smith, N. A. (2023). How language model hallucinations can snowball. https://arxiv.org/abs/2305.13534
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2 (hallucination), chapter 7 (finetuning hyperparameters), chapter 8 (formatting data).
