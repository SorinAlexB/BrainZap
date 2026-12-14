# 12.20 Capstone: pretrain and fine-tune a small LLM

> Track: **Core** · Time: ~90 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [12.8 Pretraining and scaling laws](../08-pretraining-and-scaling-laws/README.md), [12.12 Instruction tuning (SFT)](../12-instruction-tuning/README.md), [12.13 LoRA and parameter-efficient fine-tuning](../13-lora-and-peft/README.md), [12.19 Evaluating LLMs](../19-evaluating-llms/README.md)
>
> You will be able to: run the whole small-model pipeline (pretrain on raw text, fine-tune on instructions with LoRA, evaluate before and after on held-out data), compare it against full fine-tuning and training from scratch, put an honest error bar on each score, and read the failures.

**Origin.** This chapter follows the recipe that turned language models into assistants: unsupervised pretraining, then supervised fine-tuning on instruction and response pairs ([Radford et al. 2018](#references), [Ouyang et al. 2022](#references)), with the fine-tuning done through low-rank adapters ([Hu et al. 2022](#references)). Nothing here is new. The point is to connect chapters 12.7, 12.8, 12.12, 12.13 and 12.19 into one experiment you can inspect end to end.

## Why this matters

Each earlier chapter gave you one stage. Real projects fail between the stages: the held-out data leaks into pretraining, the fine-tuning loss falls but exact match does not, a "better" method wins by two examples out of two hundred, a baseline that was never run would have matched it. A capstone is where you practise the habits that prevent this: a fixed held-out set, a measurement before any training, baselines, error bars, and reading the wrong answers.

## Intuition

The task is small enough to run in a minute and exact enough to score without a judge. A prompt names one of four tasks and gives a string of 3 to 5 digits; the model must write the answer.

| task | example prompt input | answer |
| --- | --- | --- |
| `last` | `4821` | `1` |
| `reverse` | `4821` | `1284` |
| `max` | `4821` | `8` |
| `even` | `4821` | `no` |

The pipeline has three stages, and the second stage is where the skill comes from.

```mermaid
flowchart LR
    A["raw statements<br/>'4821 reversed is 1284.'"] -->|pretrain: next character| B[base model]
    B -->|measure| M0[before: exact match]
    B -->|LoRA SFT on<br/>'task: reverse / input: 4821 / output:'| C[adapted model]
    C -->|measure| M1[after: exact match, with error bars]
    B -.->|baselines| D[full fine-tune, training from scratch]
    D -.-> M1
```

Pretraining text contains the facts ("the last digit of 7763 is 3.", "is 636 even? yes.") in a format that is different from the instructions the user will send. This stands in for web text, which contains the facts of the world but not in the form of "task: ... output:". The base model has the knowledge but does not know it is being asked. Fine-tuning teaches the question format, and a model that already has the knowledge needs far fewer examples to do it than one that must learn the rule from them. We test that claim, at one data size, instead of assuming it.

## The idea, precisely

**Held-out data.** The test set is a set of (task, digit string) pairs that appear nowhere in training. The split removes any test pair from the instruction examples, and the pretraining text never contains a digit string that is used in a test prompt (otherwise the model could memorise the answer from the pretraining text, which is the contamination problem of [12.19](../19-evaluating-llms/README.md)). A test score then measures the learned rule.

**Metrics.**

- *Exact match*: the fraction of prompts whose greedy answer equals the reference string exactly. A single wrong digit counts as wrong, which is strict, and right for a task with one correct answer.
- *Response loss*: the mean cross-entropy over the answer tokens and the end-of-text token, given the prompt. It is smoother than exact match and shows progress before accuracy moves.
- *Old-skill loss*: the next-character loss on held-out pretraining text, a meter of how much the base model's original behaviour survives fine-tuning.

**Error bars.** A score of k hits out of n has sampling noise: another draw of n test items would give a different k. The 95% Wilson interval for a proportion is

```text
centre = (p + z²/2n) / (1 + z²/n),   half-width = z · √( p(1−p)/n + z²/4n² ) / (1 + z²/n),   z = 1.96, p = k/n
```

It stays inside [0, 1] and behaves for p near 0 or 1, where the textbook p ± z√(p(1−p)/n) does not ([exercise 1](exercises.md)). With n = 200, an interval is wide: a difference of a few examples between two methods is not evidence.

**LoRA.** For each frozen linear layer with weight W₀, the adapted layer computes W₀x + (α/r) B A x, with trainable A (r × d_in) and B (d_out × r), B = 0 at the start ([12.13](../13-lora-and-peft/README.md)). Here r = 8 and α = 16 on all four linear layers of every block.

## Build it

Everything is in [`src/capstone_llm.py`](src/capstone_llm.py): a character tokenizer with `<pad>` and `<eos>`, a small GPT (the pre-norm, learned-position design of [12.7](../07-gpt-from-scratch/README.md), with a separate output layer instead of tied weights, and with the layer names `qkv`, `proj`, `fc1`, `fc2` that the LoRA code of 12.13 targets), the LoRA layer, the task and its splits, SFT with prompt masking ([12.12](../12-instruction-tuning/README.md)), batched greedy decoding, and the metrics. The whole chapter runs in about a minute on one CPU thread.

### Step 1: the task, the splits and the decontamination check

```python
import copy
import re
import torch
from capstone_llm import (GPTConfig, TinyGPT, Tokenizer, add_lora, count_parameters, exact_match, finetune,
                          make_pretrain_text, make_splits, pretrain, respond_all, response_loss, text_loss)

torch.set_num_threads(1)   # the exact numbers below depend on the thread count, so pin it
train, test = make_splits(n_train=200, n_test=200, seed=0)
print("train", len(train), "test", len(test), "| overlap of (task, digits) pairs:", len(set(train) & set(test)))
print(repr(train[0].prompt), "->", repr(train[0].output))

test_inputs = {ex.text for ex in test}
raw_text = make_pretrain_text(3000, exclude=test_inputs, seed=1)
lines = raw_text.splitlines()
print(len(lines), "pretraining lines, e.g.:", lines[:2])
leaked = sum(re.search(r"\d+", line).group() in test_inputs for line in lines)
print("pretraining lines whose digit string is a test input:", leaked)
```

The first line of the block pins PyTorch to one thread. Multi-threaded matrix products add numbers in a different order, which changes rounding, and over hundreds of training steps that is enough to move a table entry and even flip the ranking of two close models; with one thread the numbers below are reproducible on any machine.

Expected output:

```text
train 200 test 200 | overlap of (task, digits) pairs: 0
'task: max\ninput: 985\noutput: ' -> '9'
3000 pretraining lines, e.g.: ['is 914 even? yes.', 'is 7763 even? no.']
pretraining lines whose digit string is a test input: 0
```

A zero in the last line is the check that matters; it costs one line, and without it every later number is suspect. (The check compares whole digit strings: the string `003` also occurs inside `0030`, which is a different input.) Notice that the same digit string can appear in training under a different task. That is allowed: the test pairs differ in (task, input), so what is tested is whether the model has learned each rule.

### Step 2: pretrain on raw text

```python
tok = Tokenizer(raw_text + "".join(ex.prompt + ex.output for ex in train + test))
data = torch.tensor(tok.encode(raw_text))
cut = int(0.9 * len(data))
pre_train, pre_val = data[:cut], data[cut:]

torch.manual_seed(0)
base = TinyGPT(GPTConfig(vocab_size=tok.vocab_size))
losses = pretrain(base, pre_train, steps=1500)
print(f"vocabulary {tok.vocab_size}, parameters {count_parameters(base):,}, ln V = {torch.log(torch.tensor(float(tok.vocab_size))):.2f}")
print(f"pretraining loss: first step {losses[0]:.2f}, last step {losses[-1]:.2f}; held-out text loss {text_loss(base, pre_val):.3f}")
```

Expected output:

```text
vocabulary 37, parameters 107,941, ln V = 3.61
pretraining loss: first step 3.81, last step 0.54; held-out text loss 0.585
```

The starting loss is near ln V, a guess among all characters. Held-out statements are not zero because the digits are random, and a random digit costs ln 10 = 2.30 nats; the sentence frames are predictable.

### Step 3: measure before you fine-tune

```python
before = exact_match(base, tok, test)
print("before fine-tuning, exact match:", {k: round(v, 3) for k, v in before.items()})
print(f"response loss on the test set: {response_loss(base, tok, test):.2f}")
for ex, ans in list(zip(test, respond_all(base, tok, test)))[:3]:
    print(f"  {ex.task:7} {ex.text:6} expected {ex.output!r:8} base model wrote {ans!r}")
```

Expected output:

```text
before fine-tuning, exact match: {'even': 0.0, 'last': 0.0, 'max': 0.0, 'reverse': 0.0, 'all': 0.0}
response loss on the test set: 8.17
  even    003    expected 'no'     base model wrote 'last'
  even    008    expected 'yes'    base model wrote 'last'
  even    0216   expected 'yes'    base model wrote 'last'
```

The base model knows the facts of the task but not the question format, so it scores zero: nothing in pretraining told it that text after `output: ` should be an answer. This is the baseline against which any fine-tuning gain is read. Never skip it: a fine-tuned model that is "good" at 80% is a different result if the base model already scored 75%.

### Step 4: LoRA fine-tuning

```python
lora = add_lora(copy.deepcopy(base), r=8, alpha=16)
trainable, total = count_parameters(lora, trainable_only=True), count_parameters(lora)
print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.1f}%)")
torch.manual_seed(1)
sft_losses = finetune(lora, tok, train, steps=300, lr=1e-2)
print(f"SFT loss on response tokens: first step {sft_losses[0]:.2f}, last step {sft_losses[-1]:.3f}")
```

Expected output:

```text
trainable parameters: 16,384 of 124,325 (13.2%)
SFT loss on response tokens: first step 8.29, last step 0.041
```

The learning rate is 10 times higher than for full fine-tuning below, as in 12.13: the adapter starts at zero and its output is scaled by α/r. The loss is computed on the answer and end-of-text tokens only; the prompt is masked ([12.12](../12-instruction-tuning/README.md)).

### Step 5: measure after, against baselines

Two baselines make the number mean something. Full fine-tuning updates all weights of the same base model on the same data. Training from scratch gives the same architecture and the same data but no pretraining, to test whether pretraining was needed at all.

```python
from statsmodels.stats.proportion import proportion_confint

torch.manual_seed(1)
full = copy.deepcopy(base)
finetune(full, tok, train, steps=300, lr=3e-3)
torch.manual_seed(1)
scratch = TinyGPT(GPTConfig(vocab_size=tok.vocab_size))
finetune(scratch, tok, train, steps=300, lr=3e-3)

models = {"base (no SFT)": base, "LoRA r=8": lora, "full fine-tune": full, "scratch + SFT": scratch}
results = {}
print(f"{'model':16}{'trainable':>10}{'response loss':>15}{'exact match':>13}   95% Wilson")
for name, m in models.items():
    em = exact_match(m, tok, test)
    results[name] = em
    k = round(em["all"] * len(test))
    lo, hi = proportion_confint(k, len(test), alpha=0.05, method="wilson")
    n_train = count_parameters(m, trainable_only=name != "base (no SFT)")
    print(f"{name:16}{n_train:>10,}{response_loss(m, tok, test):>15.3f}{em['all']:>13.3f}   [{lo:.2f}, {hi:.2f}]")
print()
print(f"{'model':16}" + "".join(f"{t:>9}" for t in ["even", "last", "max", "reverse"]))
for name, em in results.items():
    print(f"{name:16}" + "".join(f"{em[t]:>9.2f}" for t in ["even", "last", "max", "reverse"]))
```

Expected output:

```text
model            trainable  response loss  exact match   95% Wilson
base (no SFT)      107,941          8.171        0.000   [0.00, 0.02]
LoRA r=8            16,384          0.135        0.845   [0.79, 0.89]
full fine-tune     107,941          0.146        0.855   [0.80, 0.90]
scratch + SFT      107,941          1.015        0.605   [0.54, 0.67]

model                even     last      max  reverse
base (no SFT)        0.00     0.00     0.00     0.00
LoRA r=8             0.94     1.00     0.87     0.52
full fine-tune       0.94     0.98     0.85     0.61
scratch + SFT        0.87     0.84     0.57     0.07
```

Read it as follows. Base to LoRA is a jump from 0 to 0.845, far outside any error bar. LoRA (0.845) and full fine-tuning (0.855) differ by two prompts out of 200 and lie well inside each other's intervals, so in this single run we cannot say which is better, although LoRA trains 16,384 parameters, 15% of the base model's 107,941. Training from scratch on the same 200 examples is clearly worse, and the per-task table shows where: the two pretrained models get 0.52 and 0.61 on `reverse`, the hardest task, and the scratch model gets 0.07. That is the value of pretraining in this experiment: the facts were already in the weights, and 200 instruction examples taught the format. All numbers come from one seed of each method; [exercise 4](exercises.md) asks you to vary things and see how stable the ranking is.

### Step 6: forgetting, and reading the failures

Fine-tuning changes the model, so check what the base model could do that the new one can no longer do.

```python
for name in ["base (no SFT)", "LoRA r=8", "full fine-tune"]:
    print(f"{name:16} held-out pretraining-text loss {text_loss(models[name], pre_val):.2f}")

answers = respond_all(lora, tok, test)
wrong = [(ex, a) for ex, a in zip(test, answers) if a != ex.output]
print(f"\nLoRA model: {len(wrong)} wrong of {len(test)}; by task:",
      {t: sum(ex.task == t for ex, _ in wrong) for t in ["even", "last", "max", "reverse"]})
rev = [(ex, a) for ex, a in wrong if ex.task == "reverse"]
short = [(ex, a) for ex, a in rev if ex.output.startswith(a)]
print(f"reverse failures: {len(rev)}, of which the answer is a too-short prefix of the right one: {len(short)}")
for ex, a in rev[:6]:
    print(f"  reverse {ex.text}: expected {ex.output}, wrote {a}")
```

Expected output:

```text
base (no SFT)    held-out pretraining-text loss 0.58
LoRA r=8         held-out pretraining-text loss 3.06
full fine-tune   held-out pretraining-text loss 3.42

LoRA model: 31 wrong of 200; by task: {'even': 3, 'last': 0, 'max': 7, 'reverse': 21}
reverse failures: 21, of which the answer is a too-short prefix of the right one: 16
  reverse 02714: expected 41720, wrote 4172
  reverse 02906: expected 60920, wrote 6092
  reverse 0484: expected 4840, wrote 48
  reverse 0487: expected 7840, wrote 78
  reverse 1097: expected 7901, wrote 7101
  reverse 14131: expected 13141, wrote 1314
```

The loss on plain statements rises from 0.58 to 3.06 after LoRA and to 3.42 after full fine-tuning: both models have largely lost their original behaviour, because 300 steps on instruction-formatted text only pushed the model away from writing statements. LoRA forgot a little less than full fine-tuning in this run (3.06 against 3.42), which points the same way as the finding of Biderman et al. ([2024](#references)) that LoRA "learns less and forgets less". But this is one run on a toy model, and the two methods used different learning rates (1e-2 and 3e-3), so treat the difference as unproven. In a real system the remedies are to mix some pretraining-style text into fine-tuning, or to keep the adapter separate so that the base model can be used unchanged by switching the adapter off.

The failures are concentrated in `reverse` (21 of 31). Sixteen of those 21 answers are a prefix of the right answer: the model stopped early and left off the last digit or two, which are the first digits of the input. Exact match scores such an answer as completely wrong, although most digits are right. One hypothesis is that the model has to keep track of how many digits are left to write, which is harder than copying; if that is right, accuracy should fall with input length ([exercise 2](exercises.md) checks it). Whether partial credit is the right measure depends on what the answer is used for.

## Use it

The same adapter in Hugging Face's `peft` library is a configuration object. It is shown for reference only (it needs a model download, which this book avoids), with `target_modules` naming the same four layers as our `targets`:

```python
# no-run
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("some-small-open-model")      # any open-weight causal LM
config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    task_type="CAUSAL_LM")
model = get_peft_model(model, config)
model.print_trainable_parameters()
```

The Wilson interval in Step 5 already came from `statsmodels`; [exercise 1](exercises.md) asks you to write it and check that the two agree.

## A rubric for your own capstone

Use this to grade your own variation (a new task, a different base text, another rank), or someone else's.

| criterion | weak | solid | strong |
| --- | --- | --- | --- |
| Held-out data | test examples also in training | disjoint pairs | disjoint pairs and a check that pretraining text does not contain test items |
| Baseline | none | the model before fine-tuning | before, full fine-tuning and from scratch |
| Metrics | training loss only | exact match | exact match with an interval, a loss, and an old-skill meter |
| Error bars | none | an interval on the main score | an interval, plus more than one seed or a paired test |
| Claims | "LoRA is better" | "LoRA matches full fine-tuning here" | the same claim, with its limits (one seed, 200 examples, a toy task) |
| Failure analysis | none | accuracy per task | specific wrong answers, a hypothesis and a test of it |
| Reproducibility | not seeded | seeded | seeded, with the commands and expected numbers in the README |

## Common mistakes

- **Testing on what the model has seen.** Duplicates between train and test, or test items in pretraining text, inflate the score. Check overlap in code, as in Step 1.
- **No "before" measurement.** Without it a gain cannot be attributed to the fine-tuning.
- **Declaring a winner from a small difference.** At n = 200 an interval is roughly ±5 to ±7 points wide on each side. Two scores 4 points apart are a tie; use a paired test on the same examples ([exercise 5](exercises.md)) and several seeds.
- **Training on the prompt.** Without the mask, the loss counts easy prompt tokens and the model spends capacity on predicting the template. The mask is two lines of code ([12.12](../12-instruction-tuning/README.md)).
- **Reading only the headline number.** Overall exact match hid that `reverse` was the weak task. Always break results down by task and look at actual wrong answers.
- **Changing several things at once.** One comparison changed pretraining (scratch against base). Another changed the method (LoRA against full). Keep them separate, or you cannot say what caused a difference.

## Summary

- A small-model pipeline is pretrain, measure, fine-tune, measure again, with baselines: the model before fine-tuning, full fine-tuning and training from scratch.
- The held-out set must be disjoint from the instruction data and from the pretraining text, and that must be checked in code.
- LoRA with r = 8 trains 16,384 parameters, 15% of this tiny model's 107,941 (a far smaller share for real models), and here matches full fine-tuning within error bars.
- Pretraining paid off: from scratch, the same 200 instruction examples gave a much worse model.
- Report intervals, not points. Fine-tuning shifts the model, so measure forgetting and read the failures.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Radford, A., Narasimhan, K., Salimans, T., Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI technical report.
- Ouyang, L., Wu, J., Jiang, X., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*. https://arxiv.org/abs/2203.02155
- Biderman, D., Portes, J., Ortiz, J. J. G., et al. (2024). LoRA learns less and forgets less. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2405.09673
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). LoRA: low-rank adaptation of large language models. *ICLR 2022*. https://arxiv.org/abs/2106.09685
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209-212.
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Chapters 5 to 7 and appendix E (parameter-efficient fine-tuning with LoRA).
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapters on pretraining and fine-tuning.
