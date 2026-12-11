# 12.1 Language modeling from n-grams to neural nets

> Track: **Core** · Time: ~75 min · Prerequisites: [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [8.6 Loss functions](../../08-deep-learning-core/06-loss-functions/README.md)
>
> You will be able to: write down what a language model computes, build and smooth a character n-gram model, measure any language model with perplexity, and explain why neural models replaced counting.

**Origin.** Claude Shannon built letter and word n-gram "approximations to English" in his 1948 paper that founded information theory ([Shannon 1948](#references)). Bengio, Ducharme, Vincent and Jauvin replaced the count tables with a neural network over learned word embeddings in 2003 ([Bengio et al. 2003](#references)). Every model in this part, up to the largest chat model, is still trained on the same objective: predict the next token.

## Why this matters

A large language model (LLM) is a next-token predictor. If you do not know what "the probability of a text" means, you cannot read a training curve ("loss 1.48"), compare two models ("perplexity 12 versus 9"), or see why a model that memorised its training set is useless. This chapter builds the measuring stick, perplexity, on the simplest model that works, and then shows the step to a neural model that every later chapter extends.

## Intuition

Read "to be or not to b". You are almost sure the next character is "e". A language model makes that guess a number: it assigns a probability to every possible next character (or word, or token), and the probabilities sum to 1.

The simplest way to get those numbers is to count. Go through a lot of text, and every time you see "to b", note which character came next. If "e" followed 97 times out of 100, say P(e | "to b") = 0.97. That table of counts is an **n-gram model**: it predicts from the last n − 1 symbols only. With n = 5 the context is "to b".

Counting has two problems that drive the rest of the chapter:

1. **Sparsity.** Most long contexts never appear in the training text, so their counts are zero and the model has nothing to say. Longer contexts help only if you have astronomically more data.
2. **No sharing.** The table for "to b" knows nothing about "so b" or "To b". Each context is learned alone.

A neural language model fixes both: it maps each symbol to a vector (an embedding) and computes the next-symbol probabilities with a function shared by all contexts.

## The idea, precisely

**A language model** is a probability distribution over sequences x₁, x₂, ..., x_T of symbols from a vocabulary of size V. By the chain rule of probability, any such distribution can be written as a product of next-symbol predictions:

```text
P(x₁, ..., x_T) = P(x₁) · P(x₂ | x₁) · P(x₃ | x₁, x₂) · ... · P(x_T | x₁, ..., x_{T-1})
                = Π_t P(x_t | x_<t)
```

This is not an approximation. It is why "predict the next token" is enough to model whole texts, and why you can generate text by sampling one symbol at a time and feeding it back in.

**The n-gram assumption** is the approximation: only the last n − 1 symbols matter.

```text
P(x_t | x_<t) ≈ P(x_t | x_{t-n+1}, ..., x_{t-1})
```

With h the context (the previous n − 1 symbols) and count(h, c) the number of times c followed h in the training text, the maximum-likelihood estimate is count(h, c) / count(h). It gives probability 0 to anything unseen, and log 0 = −∞, so one unseen pair makes the probability of a whole test text 0. **Add-k smoothing** pretends every symbol was seen k extra times after every context:

```text
P(c | h) = (count(h, c) + k) / (count(h) + k·V)
```

With k = 1 this is Laplace's rule. The k·V in the denominator keeps the probabilities summing to 1: the numerators add up to count(h) + k·V. Better smoothing methods exist (Kneser-Ney is the classic, compared in [Chen and Goodman 1999](#references)); add-k is enough to see the trade-off.

**Measuring a model.** The average negative log-likelihood of a held-out text, in nats per symbol, is the cross-entropy between the text and the model ([3.14](../../03-probability-and-statistics/14-information-theory/README.md)):

```text
H = −(1/T) Σ_t ln P(x_t | x_<t)
```

It is exactly the cross-entropy loss you minimise when training a classifier whose classes are the V symbols. **Perplexity** is its exponential:

```text
PPL = exp(H)
```

Perplexity reads as "the model is as unsure as if it chose uniformly among PPL symbols". A model that knows nothing and predicts 1/V for every symbol has H = ln V and PPL = V. A perfect model has PPL = 1. Two rules: compare perplexities only on the same test text with the same vocabulary (a word-level and a character-level perplexity are different units), and always on text the model did not train on.

**A neural model** with a fixed context of k symbols (Bengio et al. 2003) looks up a d-dimensional embedding e(x) for each context symbol, concatenates them, and computes

```text
logits = W₂ · tanh(W₁ · [e(x_{t-k}); ...; e(x_{t-1})] + b₁) + b₂        (a vector of V numbers)
P(x_t = c | context) = softmax(logits)_c
```

It is trained by minimising H on the training text with gradient descent. Its size is fixed by the layer widths, not by the number of distinct contexts.

**A recurrent model** drops the fixed window. A GRU (Cho et al. 2014) reads one character at a time and keeps a hidden state h_t ∈ ℝ^H that summarises everything so far: h_t = GRU(e(x_t), h_{t−1}), then logits_t = W h_t + b predicts x_{t+1}. The parameter count does not depend on how far back it can look, and in principle the state can carry information from any distance (in practice gradients through many steps shrink or blow up; see [9.3](../../09-architectures/03-rnns-and-lstms/README.md)). Training uses **truncated backpropagation through time**: cut the text into chunks of T characters and backpropagate only within a chunk. There are two ways to feed the chunks. *Stateless*: each step takes random windows of T characters and starts from h = 0, so every window pretends to be the beginning of a text. *Stateful*: sweep the text in order, as B parallel streams; batch b + 1 continues where batch b stopped, and the final state of one batch is the initial state of the next, with `.detach()` so the gradient stops at the chunk border (otherwise the graph would grow with every batch). Stateful training matches how the model will be used (a long running text), at the price of less random batches.

## Build it

The corpus is the first 299,868 characters of the "tiny Shakespeare" file from Karpathy's char-rnn repository, stored in [`data/tinyshakespeare.txt`](data/tinyshakespeare.txt). Shakespeare's plays are in the public domain. The code lives in [`src/ngram_lm.py`](src/ngram_lm.py) and, for Step 7, [`src/gru_char_lm.py`](src/gru_char_lm.py).

### Step 1: load and split the text

The last 10% is the validation text: never trained on, only measured. We fix the vocabulary to every character in the file, so both splits share it.

```python
import math
import numpy as np
import torch
from ngram_lm import CharNGram, MLPLanguageModel, make_windows, train_lm, eval_nll


text = open("data/tinyshakespeare.txt", encoding="utf-8").read()
split = int(0.9 * len(text))
train_text, val_text = text[:split], text[split:]
vocab = sorted(set(text))
print(f"{len(text):,} characters, vocabulary V = {len(vocab)}")
print(f"train {len(train_text):,}, validation {len(val_text):,}")
print(repr(text[:60]))
```

```text
299,868 characters, vocabulary V = 62
train 269,881, validation 29,987
'First Citizen:\nBefore we proceed any further, hear me speak.'
```

A model that knows nothing would have perplexity 62 here.

### Step 2: one context by hand

A trigram model (n = 3) predicts from the previous two characters. Here are the counts after "th" and what add-k smoothing does with them.

```python
tri = CharNGram(n=3, k=1.0).fit(train_text, vocab)
after_th = tri.counts["th"]
total = tri.totals["th"]
print(f"'th' appears {total} times; top followers:")
for c, n in after_th.most_common(4):
    print(f"  {c!r}: count {n:4d}  MLE {n / total:.3f}  add-1 {tri.prob('th', c):.3f}")
print(f"  'q': count {after_th['q']:4d}  MLE {0:.3f}  add-1 {tri.prob('th', 'q'):.5f}")
assert abs(tri.distribution("th").sum() - 1) < 1e-12  # a proper distribution
```

```text
'th' appears 5397 times; top followers:
  'e': count 2752  MLE 0.510  add-1 0.504
  ' ': count  690  MLE 0.128  add-1 0.127
  'a': count  613  MLE 0.114  add-1 0.112
  'i': count  465  MLE 0.086  add-1 0.085
  'q': count    0  MLE 0.000  add-1 0.00018
```

Check one number by hand: add-1 gives (2752 + 1) / (5397 + 62) = 2753 / 5459 ≈ 0.504. Smoothing takes a little probability from frequent followers and gives it to the never-seen ones, such as "q", which gets 1 / 5459 ≈ 0.00018 instead of 0.

### Step 3: perplexity as n grows

```python
print(" n   train PPL   val PPL   distinct contexts")
for n in range(1, 7):
    m = CharNGram(n, k=0.01).fit(train_text, vocab)
    print(f"{n:2d}   {m.perplexity(train_text):9.2f}   {m.perplexity(val_text):7.2f}   {len(m.counts):9,d}")
```

```text
 n   train PPL   val PPL   distinct contexts
 1       27.45     29.94           1
 2       11.21     11.99          63
 3        6.30      6.67       1,170
 4        4.07      5.22       8,028
 5        3.05      5.99      28,617
 6        2.48      8.52      65,084
```

The context counts include the start-of-text padding context (63 for n = 2 although V = 62). Read the table like a learning curve. Training perplexity falls forever: a longer context always fits the training text better. Validation perplexity falls until n = 4 and then rises. At n = 6 there are 65,084 distinct five-character contexts in 269,881 characters, so most are seen only a handful of times: the model has memorised the training text and is lost on new contexts. That is overfitting. The number of contexts is the model's real size, and it grows with n until it is limited by the length of the text itself.

### Step 4: how much to smooth

```python
for k in [1.0, 0.1, 0.01]:
    m = CharNGram(4, k=k).fit(train_text, vocab)
    print(f"4-gram, k = {k:<4}: val PPL {m.perplexity(val_text):.2f}")
```

```text
4-gram, k = 1.0 : val PPL 7.60
4-gram, k = 0.1 : val PPL 5.33
4-gram, k = 0.01: val PPL 5.22
```

k is a hyperparameter: k = 1 hands too much probability to the characters that never followed a context, so it is worse even on frequent contexts. Tune it on validation data, never on the test text.

### Step 5: generate

Generation is the chain rule run forward: sample a character from P(· | context), append it, repeat.

```python
for n in (2, 5):
    m = CharNGram(n, k=0.01).fit(train_text, vocab)
    print(f"--- n = {n}")
    print(m.sample(120, seed=1, prompt="GLOUCESTER:\n"))
```

```text
--- n = 2
GLOUCESTER:
In weatee ther; an,
Tantthe by,
NUSl me pre ther thikiidousal ppr:
OUn lpir rtour, co t has h d arcos. prar y d dfo'd re
--- n = 5
GLOUCESTER:
My uncle,
That in children,
CsU.cmcu!VR&dqaFqUUk;ogmAnA,rrsSF
eipGCdnx;StPa full; hYp&p?MIgAN
FP-dMiePrdoKWBzEE'Elh.MPfR
```

The 2-gram output has word-sized lumps and line breaks in plausible places, but almost no real words. The 5-gram output starts with real words and the line structure of verse, because four characters of context pin down most of a word. Then it derails, and the way it derails is sparsity in action. After a context seen only once or twice, the k·V = 0.62 pseudo-counts of smoothing are comparable to the real count, so there is a fair chance of sampling a character that never followed that context. The new context is then one the model has never seen, its distribution is uniform, and every later context is unseen too: the rest is random characters.

### Step 6: a neural language model

Now the Bengio-style model: embed the previous 8 characters into 32 numbers each, one hidden layer of 512 tanh units, softmax over 62 characters. `make_windows` turns the text into (8 previous characters, next character) pairs.

```python
stoi = {c: i for i, c in enumerate(vocab)}
ids_train = torch.tensor([stoi[c] for c in train_text])
ids_val = torch.tensor([stoi[c] for c in val_text])

context = 8
X_tr, y_tr = make_windows(ids_train, context)
X_va, y_va = make_windows(ids_val, context)
print(X_tr.shape, y_tr.shape)
print("first window:", repr("".join(vocab[i] for i in X_tr[0])), "->", repr(vocab[y_tr[0]]))

torch.manual_seed(0)
mlp = MLPLanguageModel(len(vocab), context, d_embed=32, d_hidden=512)
n_params = sum(p.numel() for p in mlp.parameters())
losses = train_lm(mlp, X_tr, y_tr, steps=4000, batch=256, lr=2e-3)
print(f"parameters: {n_params:,}")
print(f"loss: first step {losses[0]:.2f} (ln 62 = {math.log(62):.2f}), last 100 steps {sum(losses[-100:]) / 100:.2f}")
print(f"train PPL {math.exp(eval_nll(mlp, X_tr, y_tr)):.2f}, val PPL {math.exp(eval_nll(mlp, X_va, y_va)):.2f}")
```

```text
torch.Size([269873, 8]) torch.Size([269873])
first window: 'First Ci' -> 't'
parameters: 165,374
loss: first step 4.16 (ln 62 = 4.13), last 100 steps 1.43
train PPL 4.14, val PPL 5.46
```

The first loss is close to ln 62: an untrained network is close to uniform, which is a useful sanity check for any language model. (The last digit of the trained numbers can differ on other machines.)

The neural model with 8 characters of context gets within a few percent of the best smoothed n-gram (5.46 against 5.22) with 165,374 parameters and no table at all; an 8-gram table on this text would be almost pure memorisation. It does not win, and it overfits too (train PPL 4.14, val PPL 5.46). Two things change that: much more data, and an architecture that can use a long context selectively instead of concatenating a fixed window. That architecture is the Transformer, and in [12.7](../07-gpt-from-scratch/README.md) a small one trained on this same file beats both models here.

### Step 7: a recurrent character model, stateless against stateful

A GRU language model with a 32-dimensional embedding and 256 hidden units, trained for 1,000 steps on batches of 64 chunks of 64 characters, once stateless and once stateful. We report perplexity on the validation text read two ways: as **one stream** with the state carried along (how a recurrent model is used), and cut into **independent 64-character windows** each starting from a zero state. The batcher first: its rows continue across batches.

```python
from gru_char_lm import (GRUCharLM, StatefulBatcher, train_gru, eval_nll_stream, eval_nll_windows, sample_text,
                         temperature_probs)

torch.set_num_threads(1)   # one thread keeps trained numbers identical across machines
b = StatefulBatcher(torch.arange(100), batch=2, bptt=5)
for x, y in list(b)[:2]:
    print("x:", x.tolist(), " y:", y.tolist())
print("batch 2 row 0 starts at", list(b)[1][0][0, 0].item(), "= where batch 1 row 0 ended (", list(b)[0][1][0, -1].item(), ")")

results = {}
for stateful in (False, True):
    torch.manual_seed(0)
    gru = GRUCharLM(len(vocab), d_embed=32, d_hidden=256)
    losses = train_gru(gru, ids_train, stateful=stateful, steps=1000, batch=64, bptt=64)
    results[stateful] = gru
    name = "stateful " if stateful else "stateless"
    print(f"{name}: parameters {sum(p.numel() for p in gru.parameters()):,}, first loss {losses[0]:.2f}, last 50 {sum(losses[-50:]) / 50:.2f}, "
          f"val PPL as one stream {math.exp(eval_nll_stream(gru, ids_val)):.2f}, in 64-character windows {math.exp(eval_nll_windows(gru, ids_val)):.2f}")
print("for comparison: best n-gram (n = 4) 5.22, MLP with 8 characters 5.46, uniform 62")
```

Expected output:

```text
x: [[0, 1, 2, 3, 4], [49, 50, 51, 52, 53]]  y: [[1, 2, 3, 4, 5], [50, 51, 52, 53, 54]]
x: [[5, 6, 7, 8, 9], [54, 55, 56, 57, 58]]  y: [[6, 7, 8, 9, 10], [55, 56, 57, 58, 59]]
batch 2 row 0 starts at 5 = where batch 1 row 0 ended ( 5 )
stateless: parameters 240,638, first loss 4.14, last 50 1.26, val PPL as one stream 4.32, in 64-character windows 4.50
stateful : parameters 240,638, first loss 4.14, last 50 1.22, val PPL as one stream 4.50, in 64-character windows 4.99
for comparison: best n-gram (n = 4) 5.22, MLP with 8 characters 5.46, uniform 62
```

Both GRUs, with the same 240,638 parameters, beat the best n-gram (5.22) and the 8-character MLP (5.46) by a clear margin (4.32 and 4.50 against 5.22), although neither is anywhere near finished training: a recurrent state can use context of any length without a table that grows with it. The surprise is the comparison between the two: **stateful training is not better here**. Read as one stream the stateless model is better (4.32 against 4.50), and the stateful model suffers more when evaluated in fresh 64-character windows (4.99 against 4.50): it has learned to lean on a state carried across chunk borders, so it is the weaker of the two when that state is missing, and the stateless model, which has always started from zero, loses little (4.50 against 4.32). With 1,000 steps the stateless model also sees much more varied batches (random windows from everywhere), while the stateful model's batches walk through the same 64 streams in order, so the stateful batches are more correlated with each other. The usual advice that stateful training suits long running text is a statement about *deployment*: if the model will always be run on a continuous stream, stateful training can give it practice in using long-range state; this small experiment gives no evidence that it gains accuracy.

Now sampling. `temperature_probs(logits, T)` is softmax(logits / T), the same function as in [12.11](../11-decoding-and-sampling/README.md): T below 1 sharpens the distribution toward the most likely character, T above 1 flattens it. We start from the prompt "First Citizen:" plus a newline and draw 150 characters at three temperatures from the stateless model.

```python
prompt = [stoi[c] for c in "First Citizen:\n"]
for T in (0.5, 1.0, 1.5):
    out = sample_text(results[False], prompt, 150, temperature=T, seed=3)
    print(f"--- temperature {T}")
    print("".join(vocab[i] for i in out[len(prompt):]))
logits = results[False](torch.tensor([prompt]))[0][0, -1]
print("entropy of the next-character distribution after the prompt:",
      {T: round(float(-(temperature_probs(logits, T) * temperature_probs(logits, T).log()).sum()), 2) for T in (0.5, 1.0, 1.5)})
```

Expected output:

```text
--- temperature 0.5
Well, come his father's death;
Which is your brother God's days,
Which we will be consul,
No more of your grace and blood the people
By hand and frien
--- temperature 1.0
What is lustich,--

LADY ANNE:
Well mine eyes the sweet like Aufidius he spites: he be
The Tower, pray fellow,--a disconder her hatred fair
Therefore 
--- temperature 1.5
Vury! unless's, mely.
Hink you well city:
Were be it do 'ittious more of our jitsubrives,
Then rewise, fellow,--add; and
Than duth, did sajeswerm.

VA
entropy of the next-character distribution after the prompt: {0.5: 1.66, 1.0: 2.48, 1.5: 2.87}
```

Lower temperature gives more conventional (and more repetitive) text; at T = 1 the sample is plausible Shakespeare-like prose with invented words; at T = 1.5 spelling starts to fall apart. The printed entropy of the next-character distribution grows with T (1.66, 2.48 and 2.87 nats), as expected from flattening the same logits. Compare these samples with the n-gram samples of Step 5: the GRU gets names, line structure and punctuation right over longer stretches, but it has been trained for only a few minutes, so it still invents words.

## Use it

PyTorch's `F.cross_entropy` is the same H we computed by hand: the mean of −ln softmax(logits)[target].

```python
import torch.nn.functional as F

torch.manual_seed(0)
logits = torch.randn(5, len(vocab))
targets = torch.tensor([3, 0, 61, 7, 7])
by_hand = -(logits.log_softmax(dim=1)[torch.arange(5), targets]).mean()
print(f"by hand {by_hand.item():.6f}, F.cross_entropy {F.cross_entropy(logits, targets).item():.6f}")
```

```text
by hand 4.255769, F.cross_entropy 4.255769
```

A deeper check connects the two halves of the chapter. A "neural bigram" is just a V × V table W of logits, one row per previous character. Its full-batch cross-entropy on the training text only depends on how often each pair occurred, so with N[a, b] the number of times b followed a,

```text
H(W) = −(1/Σ N) · Σ_a Σ_b N[a, b] · ln softmax(W[a])_b
```

Minimising this is a separate softmax regression per row, and each row's optimum is softmax(W[a]) = N[a, ·] / Σ_b N[a, b]: the count-based estimate (approached as the logits of never-seen pairs go to −∞; rows of characters that never occur stay at uniform). Gradient descent should rediscover the counting model.

```python
V = len(vocab)
N = torch.zeros(V, V)
N.index_put_((ids_train[:-1], ids_train[1:]), torch.ones(len(ids_train) - 1), accumulate=True)

W = torch.zeros(V, V, requires_grad=True)
opt = torch.optim.Adam([W], lr=0.1)
for step in range(2000):
    loss = -(N * W.log_softmax(dim=1)).sum() / N.sum()
    opt.zero_grad()
    loss.backward()
    opt.step()

count_bigram = CharNGram(2, k=0.0).fit(train_text, vocab)  # k = 0: plain counts (MLE)
p_counts = torch.tensor(np.stack([count_bigram.distribution(c) for c in vocab]), dtype=torch.float32)
seen = N.sum(dim=1) > 0
gap = (W.softmax(dim=1) - p_counts)[seen].abs().max().item()
print(f"final loss {loss.item():.4f} nats = train cross-entropy of the count model {count_bigram.nll(train_text):.4f}")
print(f"P(h | t): gradient descent {W.softmax(1)[stoi['t'], stoi['h']].item():.4f}, counts {count_bigram.prob('t', 'h'):.4f}")
print(f"largest gap over the whole table: {gap:.4f}")
```

```text
final loss 2.4165 nats = train cross-entropy of the count model 2.4163
P(h | t): gradient descent 0.3358, counts 0.3358
largest gap over the whole table: 0.0003
```

Counting is the closed-form solution of the same optimisation problem; gradient descent only pays off once the model is too big to be a table, as with the MLP above. (The difference in the fourth decimal is gradient descent stopping just short of the exact minimum.)

## Common mistakes

- **Comparing perplexities across vocabularies.** Character-level perplexity 5 and word-level perplexity 100 are not comparable: one is per character, the other per word. Convert both to bits per character (or per byte) first, or compare only models with the same tokenizer.
- **Measuring on training text.** Training perplexity always improves with model size (Step 3). Only held-out perplexity tells you about the model.
- **Forgetting smoothing.** An unsmoothed model assigns probability 0 to one unseen pair and the test perplexity becomes infinite. If you see `inf` or `nan`, look for a zero probability.
- **Mixing bits and nats.** `math.log` is natural log, so H is in nats and PPL = e^H. If a paper reports bits, PPL = 2^H. The perplexity is the same either way; the cross-entropy number is not.
- **Not checking the first loss.** An untrained model's loss should be about ln V. Much higher means broken initialisation or a label bug.

## Summary

- A language model assigns P(x₁..x_T) = Π_t P(x_t | x_<t): next-symbol prediction is exact by the chain rule.
- An n-gram model estimates P(c | h) by counting, with add-k smoothing (count + k) / (count(h) + kV) to avoid zeros.
- Cross-entropy H = −(1/T) Σ ln P(x_t | x_<t) on held-out text; perplexity = e^H; a uniform model has PPL = V.
- Longer n-gram contexts overfit because the number of contexts explodes; validation perplexity is U-shaped in n.
- A neural LM shares parameters across contexts through embeddings; trained on cross-entropy, a bigram logit table recovers the count model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
- Bengio, Y., Ducharme, R., Vincent, P., Jauvin, C. (2003). A neural probabilistic language model. *Journal of Machine Learning Research*, 3, 1137–1155. https://www.jmlr.org/papers/v3/bengio03a.html
- Chen, S. F., Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech & Language*, 13(4), 359–394. https://doi.org/10.1006/csla.1999.0128
- Jurafsky, D., Martin, J. H. *Speech and Language Processing*, 3rd ed. draft, chapter "N-gram Language Models". https://web.stanford.edu/~jurafsky/slp3/
- Karpathy, A. char-rnn (tiny Shakespeare data file). https://github.com/karpathy/char-rnn
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*. https://arxiv.org/abs/1406.1078
- Karpathy, A. (2015). The unreasonable effectiveness of recurrent neural networks (blog post on character-level RNNs). https://karpathy.github.io/2015/05/21/rnn-effectiveness/
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 14, "Processing Sequences Using RNNs and CNNs" (char-RNN).
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Chapter 5 (cross-entropy and perplexity).
