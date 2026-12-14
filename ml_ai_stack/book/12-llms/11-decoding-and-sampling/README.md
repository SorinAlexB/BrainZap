# 12.11 Decoding and sampling

> Track: **Core** · Time: ~60 min · Prerequisites: [12.7 A GPT from scratch](../07-gpt-from-scratch/README.md), [3.3 Random variables and distributions](../../03-probability-and-statistics/03-random-variables/README.md)
>
> You will be able to: turn a model's next-token logits into text with greedy search, beam search, temperature, top-k, top-p and min-p sampling and repetition penalties, and predict exactly which probabilities each method produces.

**Origin.** Beam search comes from speech recognition (Lowerre's HARPY system, 1976). Top-k sampling for neural text was popularised by Fan, Lewis and Dauphin (2018), and nucleus (top-p) sampling was introduced by Holtzman et al. (2020), who showed that maximising likelihood makes language models produce dull, repetitive text ([references](#references)).

## Why this matters

A trained language model does not output text. It outputs a probability distribution over the next token, again and again. The rule that turns those distributions into one sequence, the **decoding strategy**, matters a great deal: the same model can loop on "the the the" or write varied, readable text depending on two numbers in the API call. Every LLM API exposes `temperature`, `top_p` and often `top_k`; knowing exactly what they do lets you pick them for a task (deterministic extraction versus brainstorming) instead of copying defaults.

## Intuition

Suppose a model has read "I would like a cup of" and scores five candidate next words. The scores are **logits** z (any real numbers); softmax turns them into probabilities.

| word | logit | prob at T = 0.5 | T = 1 | T = 2 |
| --- | --- | --- | --- | --- |
| cat | 2.0 | 0.695 | 0.496 | 0.352 |
| dog | 1.5 | 0.256 | 0.301 | 0.274 |
| car | 0.5 | 0.035 | 0.111 | 0.166 |
| sky | 0.0 | 0.013 | 0.067 | 0.129 |
| tea | -1.0 | 0.002 | 0.025 | 0.079 |

(The words are deliberately silly: decoding never looks at meaning, only at numbers.)

- **Greedy** always takes the top word, "cat". Same input, same output, every time.
- **Sampling** rolls a weighted die. With T = 1 you get "cat" about half the time.
- **Temperature** T divides the logits before softmax. T < 1 sharpens the distribution (more like greedy), T > 1 flattens it (more surprising choices, more mistakes).
- **Top-k** keeps only the k most likely words. With k = 2 only "cat" (0.622) and "dog" (0.378) remain, renormalised.
- **Top-p** keeps the fewest top words whose total probability reaches p. For p = 0.8 that is three words, because cat + dog = 0.797 falls just short of 0.8.
- **Beam search** keeps several partial sentences alive at once and returns the one with the highest total probability, which greedy can miss.

The difference between top-k and top-p is the heart of the chapter. When the model is sure ("Once upon a" → "time"), top-p keeps one or two tokens; when it is unsure (the first word of a story), it keeps many. Top-k keeps k in both cases.

```mermaid
flowchart LR
    A[logits z] --> B["penalties<br/>(repetition, frequency)"] --> C["divide by T"] --> D["filter<br/>top-k / top-p / min-p"] --> E[softmax] --> F[sample one token] --> G[append, repeat]
```

## The idea, precisely

Let V be the vocabulary, x₁…x_t the tokens so far, and z ∈ ℝ^|V| the logits for the next token. Every method below is a function from z (and possibly the history) to the next token.

**Softmax with temperature.** For T > 0,

```text
P_T(i) = exp(z_i / T) / Σ_j exp(z_j / T)
```

As T → 0, P_T puts all mass on the arg-max (greedy). As T → ∞, P_T → uniform. T = 1 is the model's own distribution. Code subtracts max(z) first, which changes nothing mathematically but prevents overflow ([2.17 Numerical stability](../../02-math-foundations/17-numerical-stability/README.md)).

**Greedy decoding.** x_{t+1} = argmax_i z_i. Deterministic.

**Beam search with width B.** Keep the B prefixes with the highest log-probability Σ log P(x_s | x_<s). At each step extend every prefix by every token, score the B·|V| candidates, keep the best B. B = 1 is greedy; a beam as wide as the number of possible prefixes, |V|^(L−1) for L steps, makes the search exhaustive. Because log-probabilities are negative, longer outputs score lower, so implementations divide by length^α when sequences can end at different times (an end-of-sequence token). Beam search approximately maximises sequence probability; it is a good fit for tasks with one right answer (translation, transcription) and a poor fit for open-ended writing.

**Top-k.** Let S_k be the k tokens with the largest logits. Sample from

```text
P(i) = P_1(i) / Σ_{j ∈ S_k} P_1(j)   for i ∈ S_k,   0 otherwise.
```

**Top-p (nucleus).** Sort tokens by probability, p₍₁₎ ≥ p₍₂₎ ≥ …. The nucleus V(p) is the smallest prefix of this list with total mass ≥ p. Equivalently, token i is kept exactly when the mass ranked strictly above it is < p, so the top token is always kept. Then renormalise over V(p) as for top-k. Holtzman et al. used p = 0.95 in their main comparisons.

**Min-p.** Keep the tokens with P(i) ≥ p_base · max_j P(j) (Nguyen et al. 2024). Like top-p it adapts to the model's confidence, but the cutoff scales with the top probability instead of with cumulative mass.

**Order of operations.** Temperature is applied before the filters (the Hugging Face convention). The order matters for top-p and min-p, because temperature changes the probabilities they threshold. It does not matter for top-k, because dividing by T > 0 does not change the ranking.

**Repetition penalties.** Two families, both edits to the logits before sampling:

- *Multiplicative* (Keskar et al. 2019, CTRL): for each token already generated, divide its logit by θ > 1. A negative logit divided by θ would go *up*, so the Hugging Face implementation multiplies negative logits by θ instead. Either way the token becomes less likely.
- *Additive* (the OpenAI API's `frequency_penalty` and `presence_penalty`): z_j ← z_j − α_freq · count_j − α_pres · [count_j > 0]. The frequency term grows with every repeat; the presence term is a flat one-off charge.

Penalties apply to every repeated token, including ones that should repeat ("the", punctuation, a variable name in code), so large values damage text.

### Why greedy text loops

A model trained on text puts high probability on continuing a pattern that already appears in its context. Once greedy emits "the the", the most likely next token is "the" again, which reinforces the pattern. Holtzman et al. showed that the probability a model assigns to its own repeated phrase grows with each repetition, and that human text is not the maximum-probability text: people regularly pick tokens the model ranks low. Sampling from a truncated distribution keeps that variety while cutting off the long tail of nonsense tokens, each individually unlikely but collectively likely enough to derail a long sample.

## Build it

The functions live in [`src/decoding.py`](src/decoding.py) and the model in [`src/decode_gpt.py`](src/decode_gpt.py). They work on a NumPy logit vector, so we first check them on the table above.

### Step 1: temperature and filters on the toy logits

```python
import numpy as np
import torch

from decoding import (softmax, top_k_filter, top_p_filter, min_p_filter,
                      repetition_penalty, frequency_presence_penalty)

np.set_printoptions(precision=3, suppress=True)

words = ["cat", "dog", "car", "sky", "tea"]
z = np.array([2.0, 1.5, 0.5, 0.0, -1.0])

for T in [0.5, 1.0, 2.0]:
    print(f"T={T}:        ", softmax(z, T))
print("top-k, k=2:   ", softmax(top_k_filter(z, 2)))
print("top-p, p=0.8: ", softmax(top_p_filter(z, 0.8)))
print("top-p, p=0.7: ", softmax(top_p_filter(z, 0.7)))
print("min-p, 0.2:   ", softmax(min_p_filter(z, 0.2)))
```

Expected output:

```text
T=0.5:         [0.695 0.256 0.035 0.013 0.002]
T=1.0:         [0.496 0.301 0.111 0.067 0.025]
T=2.0:         [0.352 0.274 0.166 0.129 0.079]
top-k, k=2:    [0.622 0.378 0.    0.    0.   ]
top-p, p=0.8:  [0.547 0.331 0.122 0.    0.   ]
top-p, p=0.7:  [0.622 0.378 0.    0.    0.   ]
min-p, 0.2:    [0.547 0.331 0.122 0.    0.   ]
```

Check one line by hand. Top-p with p = 0.8: cat alone has 0.496 < 0.8, cat + dog has 0.797 < 0.8, cat + dog + car has 0.908 ≥ 0.8, so three tokens survive and car gets 0.111 / 0.908 = 0.122. Min-p with 0.2 keeps tokens with probability ≥ 0.2 × 0.496 = 0.099, the same three.

### Step 2: penalties

Say "cat" (id 0) appeared twice and "tea" (id 4) once.

```python
print(repetition_penalty(z, [0, 0, 4], penalty=1.5))
print(frequency_presence_penalty(z, [0, 0, 4], frequency=0.5, presence=0.3))
```

Expected output:

```text
[ 1.333  1.5    0.5    0.    -1.5  ]
[ 0.7  1.5  0.5  0.  -1.8]
```

The multiplicative penalty turned cat's 2.0 into 2.0 / 1.5 and tea's −1.0 into −1.0 × 1.5: both moved down. The additive one charged cat 2 × 0.5 + 0.3 = 1.3 and tea 0.5 + 0.3 = 0.8.

### Step 3: do the samples follow the formula?

A sampler is only correct if its long-run frequencies equal the probabilities it claims. Draw 100,000 tokens with top-p = 0.8 and compare.

```python
from decoding import sample_next

rng = np.random.default_rng(0)
draws = [sample_next(z, rng, top_p=0.8) for _ in range(100_000)]
freq = np.bincount(draws, minlength=5) / len(draws)
target = softmax(top_p_filter(z, 0.8))
print("empirical:", freq)
print("formula:  ", target)
print("max gap:", round(float(np.abs(freq - target).max()), 4))
```

Expected output:

```text
empirical: [0.547 0.333 0.12  0.    0.   ]
formula:   [0.547 0.331 0.122 0.    0.   ]
max gap: 0.0019
```

The standard error of a frequency near 0.5 from 100,000 draws is √(0.25/100000) ≈ 0.0016, so a gap of 0.002 is what chance alone produces. The tests in [`tests/test_decoding.py`](tests/test_decoding.py) make this a chi-square test for every method.

### Step 4: greedy can miss the most likely sequence

A two-step toy model: the first token is A (0.6) or B (0.4). After A the model is unsure among three tokens; after B it is confident.

```python
from decoding import greedy_decode, beam_search, sequence_logprob

A, B, X, Y, W = range(5)
table = {
    (): [0.6, 0.4, 0.0, 0.0, 0.0],
    (A,): [0.0, 0.0, 0.34, 0.33, 0.33],
    (B,): [0.0, 0.0, 0.9, 0.05, 0.05],
}

def toy_step(seq):
    with np.errstate(divide="ignore"):
        return np.log(np.array(table[tuple(seq)]))

for name, seq in [("greedy", greedy_decode(toy_step, [], 2)),
                  ("beam 2", beam_search(toy_step, [], 2, beam_width=2)[0])]:
    print(name, seq, "P =", round(float(np.exp(sequence_logprob(toy_step, [], seq))), 3))
```

Expected output:

```text
greedy [0, 2] P = 0.204
beam 2 [1, 2] P = 0.36
```

Greedy commits to A because 0.6 > 0.4, then can only reach 0.6 × 0.34 = 0.204. Beam search keeps B alive and finds 0.4 × 0.9 = 0.36.

### Step 5: decode a real (tiny) model

Train a 2-layer character-level GPT on the first 300,000 characters of Shakespeare (the corpus from [12.1](../01-language-modeling/README.md)) for 400 steps. This takes 10 to 30 seconds on a laptop CPU.

```python
from decode_gpt import CharTokenizer, GPTConfig, TinyGPT, train_lm

text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text))
torch.manual_seed(0)
model = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=2, n_head=4, d_model=64))
losses = train_lm(model, data, steps=400, batch_size=32, lr=3e-3, seed=0)
print(f"loss: first 10 steps {np.mean(losses[:10]):.2f}, last 20 steps {np.mean(losses[-20:]):.2f}")

def gpt_step(seq):
    """Log-probabilities of the next character given a list of ids."""
    logits = model.next_logits(torch.tensor([seq]))
    return torch.log_softmax(logits, dim=-1)[0].numpy()
```

Expected output:

```text
loss: first 10 steps 3.59, last 20 steps 1.97
```

The mean loss over the first 10 steps is about 3.6 (the very first step starts near ln 62 ≈ 4.13, a uniform guess over 62 characters), and over the last 20 steps it is about 2.0. Exact values vary slightly between PyTorch builds. Now decode the same prompt five ways:

```python
prompt = tok.encode("ROMEO:\n")
print("greedy :", repr(tok.decode(greedy_decode(gpt_step, prompt, 80))))
print("beam 4 :", repr(tok.decode(beam_search(gpt_step, prompt, 40, beam_width=4)[0])))

rng = np.random.default_rng(1)
for kw in [dict(temperature=1.0), dict(temperature=0.7), dict(top_k=5), dict(top_p=0.9)]:
    seq = list(prompt)
    for _ in range(80):
        seq.append(sample_next(gpt_step(seq), rng, **kw))
    print(kw, repr(tok.decode(seq)))
```

Your sampled text will differ in detail (it depends on the exact floats your PyTorch build produces), but the pattern is robust. Greedy and beam search fall into a loop such as `'ROMEO:\nThe the the the the ...'`. Sampling at T = 1 produces varied but often misspelled pseudo-words; T = 0.7, top-k and top-p produce more common letter patterns without looping.

### Step 6: top-p adapts, top-k does not

Count how many characters the p = 0.9 nucleus keeps after different contexts.

```python
for context in ["ROMEO:\nWhat is th", "ROMEO:\nWhat is ", "\n"]:
    lp = gpt_step(tok.encode(context))
    kept = int(np.isfinite(top_p_filter(lp, 0.9)).sum())
    print(f"{context!r:>22}: nucleus keeps {kept:2d} of {tok.vocab_size}")
```

After "th" the model is fairly sure what comes next (e, a, i, o, ...) and the nucleus is small; after a space or a newline many characters are plausible and the nucleus grows. The exact counts depend on the trained weights; the ordering (smallest after "th") is what to look for. Top-k = 5 would keep 5 in every case.

### Step 7: when to stop

Everything so far decided *which* token comes next. A decoder also needs rules for *when to stop*, and the wrong rule silently breaks downstream code. Three conditions are used, alone or together: the model emits its end-of-sequence token; the text contains a **stop sequence** (a string such as `"\n\n"` or `"Observation:"` that the caller chooses); or the **maximum number of new tokens** is reached. [`src/stopping.py`](src/stopping.py) implements all three. A stop sequence is matched on the decoded text, so it can span several tokens, the earliest match wins, and the stop string and anything after it are cut from the output.

```python
from stopping import ScriptedModel, generate, json_reply_ok

def run(target, **kw):
    m = ScriptedModel(target)          # a fake model that writes `target` exactly, then end-of-sequence
    return generate(m.step, m.token_text, [], eos_id=m.eos_id, **kw)

print(run("Paris is the capital.\nQuestion: next", max_new_tokens=60, stop_sequences=["\nQuestion:"]))
print(run("Paris is the capital.", max_new_tokens=60))
print(run("Paris is the capital.", max_new_tokens=8))
```

```text
('Paris is the capital.', 'stop_sequence')
('Paris is the capital.', 'eos')
('Paris is', 'max_tokens')
```

The three results have three different reasons. The first stops on the sequence and returns text without it, which is how an application keeps a model from writing the next turn of a dialogue for the user. The second ends on its own. The third was cut after eight tokens (characters here), and nothing in the text says so: only the returned reason does. A truncated sentence is an annoyance (this one is silently shorter than the model meant). A truncated structured reply is a failure:

```python
reply = '{"name": "Ada", "tags": ["math", "code"], "age": 36}'
for limit in (30, 100):
    text, why = run(reply, max_new_tokens=limit)
    print(f"limit {limit:>3}: reason {why:<10} valid JSON with keys name, age: {json_reply_ok(text, ['name', 'age'])}")
    print("          ", text)
```

```text
limit  30: reason max_tokens valid JSON with keys name, age: False
           {"name": "Ada", "tags": ["math
limit 100: reason eos        valid JSON with keys name, age: True
           {"name": "Ada", "tags": ["math", "code"], "age": 36}
```

With 30 tokens the object is cut inside the list, `json.loads` raises, and the validator of [13.2 Structured output](../../13-llm-and-agent-engineering/02-structured-output/README.md) would reject it, so a retry loop would burn another call to learn nothing, unless it also reads the stop reason and raises the limit. Set the limit above the longest reply you expect, treat `max_tokens` as a distinct outcome, and log it. The same function works on the character-level GPT of Step 5. With a stop sequence of a newline and a limit of 60 characters, a greedy model that loops without writing a newline ends on the limit, and the stop string never appears in the output either way:

```python
text, why = generate(gpt_step, lambda i: tok.chars[i], tok.encode("ROMEO:\n"),
                     max_new_tokens=60, stop_sequences=["\n"])
print("reason:", why, "| stop string in output:", "\n" in text)
```

```text
reason: max_tokens | stop string in output: False
```

Stop sequences also save money: generation ends the moment the string appears, so you do not pay for the tokens the model would have written next.

## Use it

Production libraries implement the same rules. Hugging Face `transformers` writes top-p the other way round: sort *ascending*, cumulative-sum, and drop tokens whose cumulative mass is ≤ 1 − p. A token survives exactly when the mass ranked above it is < p, which is our rule. Check on random logits with PyTorch:

```python
def hf_style_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    sorted_logits, idx = torch.sort(logits, descending=False)
    cum = sorted_logits.softmax(-1).cumsum(-1)
    remove_sorted = cum <= 1 - p
    remove_sorted[-1] = False                      # always keep the top token
    remove = remove_sorted.scatter(0, idx, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))

gen = torch.Generator().manual_seed(0)
agree = 0
for _ in range(1000):
    lg = torch.randn(50, generator=gen, dtype=torch.float64) * 2
    ours = np.isfinite(top_p_filter(lg.numpy(), 0.9))
    theirs = torch.isfinite(hf_style_top_p(lg, 0.9)).numpy()
    agree += bool((ours == theirs).all())
print("identical masks:", agree, "/ 1000")
```

Expected output:

```text
identical masks: 1000 / 1000
```

PyTorch's `torch.multinomial(probs, 1)` plays the role of our `sample`. With a real Hugging Face model the whole chapter is one call (optional, needs a download):

```python
# no-run
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
ids = tok("ROMEO:", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=50, do_sample=True, temperature=0.7,
                     top_k=0, top_p=0.9, repetition_penalty=1.2)
greedy = model.generate(ids, max_new_tokens=50, do_sample=False, num_beams=4)
print(tok.decode(out[0]))
```

Note `top_k=0`: Hugging Face applies top-k = 50 by default when sampling, so pass 0 to get pure top-p.

## Common mistakes

- **Treating temperature 0 as a sampling setting.** Softmax with T = 0 divides by zero. APIs that accept `temperature=0` switch to greedy decoding, and even then outputs can differ between calls because batched GPU arithmetic is not bit-for-bit deterministic.
- **Stacking filters without knowing the order.** top-k = 40 plus top-p = 0.9 means "the nucleus of the top 40", and applying top-p before or after temperature gives different sets. Change one knob at a time.
- **Using beam search for open-ended text.** Beam search maximises probability, and the most probable continuation of open-ended text is often bland or repetitive. Use it where there is one right answer.
- **Forgetting the default top-k.** Some libraries apply a top-k by default when sampling (Hugging Face uses 50), so "top-p only" may silently be "top-k and top-p".
- **Over-penalising repetition.** A repetition penalty of 2 punishes every reuse of "the", a comma, or a variable name. Values near 1.1 to 1.3 are typical; check output quality, not only the absence of loops.

## Summary

- Decoding turns per-step distributions into text; the model is fixed, the decoding rule is a choice.
- Temperature: P ∝ exp(z/T). T → 0 is greedy, T → ∞ is uniform. Apply it before top-p and min-p.
- Top-k keeps a fixed number of tokens; top-p keeps the smallest set with mass ≥ p, so its size adapts to the model's confidence; min-p keeps tokens within a factor of the top probability.
- Greedy and beam search approximately maximise probability and tend to loop on open-ended text; beam search suits one-right-answer tasks.
- Repetition penalties edit logits of seen tokens: multiplicative (CTRL, divide positive and multiply negative logits) or additive (frequency × count + presence).
- Test a sampler by comparing empirical frequencies with the formula.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Holtzman, A., Buys, J., Du, L., Forbes, M., Choi, Y. (2020). The Curious Case of Neural Text Degeneration. *ICLR 2020*. https://arxiv.org/abs/1904.09751
- Fan, A., Lewis, M., Dauphin, Y. (2018). Hierarchical Neural Story Generation. *ACL 2018*. https://arxiv.org/abs/1805.04833
- Lowerre, B. T. (1976). *The HARPY Speech Recognition System*. PhD thesis, Carnegie Mellon University.
- Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., Socher, R. (2019). CTRL: A Conditional Transformer Language Model for Controllable Generation. https://arxiv.org/abs/1909.05858
- Nguyen, M. N., et al. (2024). Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs. https://arxiv.org/abs/2407.01082
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Section 5.3, decoding strategies.
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2, section on sampling.
- Hugging Face. Text generation strategies (`transformers` documentation). https://huggingface.co/docs/transformers/generation_strategies
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2 (stopping condition).
