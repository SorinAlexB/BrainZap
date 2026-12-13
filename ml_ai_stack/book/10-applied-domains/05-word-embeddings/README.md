# 10.5 Word embeddings: word2vec and GloVe

> Track: **Core** · Time: ~75 min · Prerequisites: [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [2.8 Singular value decomposition](../../02-math-foundations/08-singular-value-decomposition/README.md), [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: train skip-gram with negative sampling and GloVe from scratch in NumPy, derive their gradients and check them, show that skip-gram secretly factorizes a shifted PMI matrix, and evaluate embeddings with nearest neighbours and analogies.

**Origin.** The idea that a word's meaning is reflected in the words around it is the *distributional hypothesis* of Zellig Harris ([1954](#references)), summed up by J. R. Firth ([1957](#references)) as "you shall know a word by the company it keeps". Bengio et al. ([2003](#references)) learned dense word vectors as the first layer of a neural language model. Tomas Mikolov and colleagues at Google made it cheap with **word2vec**: the skip-gram and CBOW models ([Mikolov et al. 2013a](#references)), then negative sampling and subsampling of frequent words ([Mikolov et al. 2013b](#references)). Pennington, Socher and Manning at Stanford proposed **GloVe**, a weighted least-squares fit to log co-occurrence counts ([Pennington et al. 2014](#references)).

## Why this matters

In a bag-of-words or TF-IDF vector ([10.4](../04-classical-nlp/README.md)) every word is its own axis, so "hotel" and "motel" are exactly as unrelated as "hotel" and "banana": their vectors are orthogonal. A classifier that learned "hotel" is a travel word learns nothing about "motel". Word embeddings give each word a short dense vector, typically 50 to 300 numbers, learned so that words used in similar contexts get similar vectors. That lets a model generalize from words it has seen to words it has seen less. The first layer of every language model, including the GPT you build in [12.7](../../12-llms/07-gpt-from-scratch/README.md), is an embedding table of exactly this kind; the difference is only what loss trains it. Embeddings also inherit the biases of their text, which you will want to measure before you ship them.

## Intuition

Look at which words appear near "king" and "queen" in a corpus:

| context word | near "king" | near "queen" | near "paris" |
| --- | --- | --- | --- |
| the | often | often | sometimes |
| palace, throne | often | often | never |
| he, his | often | rarely | never |
| she, her | rarely | often | never |
| city, streets, mayor | never | never | often |

"king" and "queen" share most of their columns, so they should be close; "paris" shares almost none, so it should be far. The two rows differ mainly in the pronoun columns. If we compress such rows into short vectors, the difference king − queen points in a "male minus female" direction, and so does man − woman. That is where the famous analogy king − man + woman ≈ queen comes from ([Mikolov, Yih and Zweig 2013](#references)).

There are two ways to get the vectors:

```mermaid
flowchart LR
    T["text"] --> P["(word, context) pairs<br/>within a window"]
    P --> S["predict: skip-gram (word2vec)<br/>SGD on pairs, one at a time"]
    P --> C["count: co-occurrence matrix X"]
    C --> G["GloVe: fit w_i . w~_j to log X_ij"]
    C --> M["PPMI matrix, then SVD"]
    S --> E["one vector per word"]
    G --> E
    M --> E
```

The prediction route and the counting route look different, but in Step 5 you will see they are close relatives: skip-gram ends up approximating a matrix of counts too.

## The idea, precisely

Notation: a vocabulary of n words; each word w has a **center vector** v_w ∈ ℝ^d (the rows of matrix V) and a **context vector** u_w ∈ ℝ^d (the rows of U). Running through the text, every word w at position i is paired with each word c at positions i − b, ..., i + b (b is the **window**). Let #(w, c) be the number of such pairs.

### Skip-gram

Skip-gram trains the vectors so that the center word predicts its context words. The original model uses a softmax over the whole vocabulary:

```text
P(c | w) = exp(u_c · v_w) / Σ_{c'=1..n} exp(u_c' · v_w)
```

and maximizes Σ log P(c | w) over all pairs. Every step costs O(n · d) for the denominator, which is slow for a vocabulary of a million words.

### Negative sampling (SGNS)

Replace "which of the n words is the context?" by a yes/no question: "is this (w, c) a real pair or a fake one?" For each real pair draw k fake context words n_1, ..., n_k from a **noise distribution** P_n, and train a logistic regression ([6.5](../../06-classical-ml/05-logistic-regression/README.md)) whose score is the dot product. With σ(x) = 1 / (1 + e^(−x)), the loss for one pair is

```text
ℓ(w, c) = − log σ(u_c · v_w) − Σ_{i=1..k} log σ(− u_{n_i} · v_w)
```

The first term pushes the real pair's score up, the rest push the fake pairs' scores down. One step now costs O(k · d) instead of O(n · d).

The gradient takes two facts: d/dx [− log σ(x)] = σ(x) − 1 and d/dx [− log σ(−x)] = σ(x). With s = u_c · v_w and s_i = u_{n_i} · v_w, the chain rule gives

```text
∂ℓ/∂v_w     = (σ(s) − 1) u_c + Σ_i σ(s_i) u_{n_i}
∂ℓ/∂u_c     = (σ(s) − 1) v_w
∂ℓ/∂u_{n_i} = σ(s_i) v_w
```

Each pair touches only k + 2 vectors. The error signal σ(s) − 1 is near 0 when the real pair already scores high, exactly as in logistic regression.

Three details from [Mikolov et al. 2013b](#references) matter in practice:

- **Noise distribution.** P_n(w) ∝ count(w)^(3/4). The power 3/4 was found empirically; it samples rare words more often than their raw frequency would.
- **Subsampling.** Very frequent words ("the", "of") appear in many pairs but say little. Each occurrence of a word with relative frequency f(w) is dropped with probability 1 − √(t / f(w)), for a threshold t (the paper uses about 10⁻⁵ on billions of words; we use 10⁻³ on our small corpus). The released C code uses a slightly different formula with the same effect.
- **Dynamic window.** For each center word the window size is drawn uniformly from 1 to b, so a context word at distance δ is used with probability (b − δ + 1) / b. Near words count more.

### What SGNS is really fitting

Collect all the terms of the loss that involve one pair of words (w, c) with score x = u_c · v_w. The real pairs contribute #(w, c) times log σ(x); and since w is a center #(w) = Σ_c #(w, c) times and each time draws k negatives, c is drawn as a negative for w about k · #(w) · P_n(c) times. So the expected loss, as a function of x alone, is

```text
L(x) = − #(w, c) log σ(x) − k #(w) P_n(c) log σ(−x)

dL/dx = − #(w, c) (1 − σ(x)) + k #(w) P_n(c) σ(x) = 0
⇒ σ(x) / (1 − σ(x)) = e^x = #(w, c) / (k #(w) P_n(c))
⇒ x* = log [ #(w, c) / (#(w) P_n(c)) ] − log k
```

If P_n were the plain unigram distribution, the bracket would be P(w, c) / (P(w) P(c)), so x* would be the **pointwise mutual information** PMI(w, c) shifted down by log k. This is the result of Levy and Goldberg ([2014](#references)): when the vectors are free enough to reach every x*, SGNS factorizes the matrix of shifted PMI values as V Uᵀ. With d much smaller than n they cannot reach every x*, and SGNS finds a low-rank compromise, weighted toward frequent pairs.

### The count-based route: PPMI and SVD

Build the co-occurrence matrix X with X_ij = #(i, j), compute PMI_ij = log [ X_ij · N / (X_i· X_·j) ] with N the total count, and keep **positive PMI**, PPMI_ij = max(PMI_ij, 0), so that unseen pairs (PMI = −∞) become 0. A truncated SVD ([2.8](../../02-math-foundations/08-singular-value-decomposition/README.md)) PPMI ≈ U_d S_d V_dᵀ then gives d-dimensional word vectors, here the rows of U_d √S_d.

### GloVe

GloVe starts from the counts too. Its motivating observation: ratios of co-occurrence probabilities carry meaning. P("solid" | "ice") / P("solid" | "steam") is large, P("gas" | "ice") / P("gas" | "steam") is small, and for a word unrelated to both, like "fashion", the ratio is near 1. Asking dot products of vectors to produce such ratios leads (with some simplifying choices, Section 3 of the paper) to wanting

```text
w_i · w̃_j + b_i + b̃_j ≈ log X_ij
```

with a word vector w_i, a separate context vector w̃_j, and two scalar biases. GloVe fits this by weighted least squares over the nonzero entries of X:

```text
J = Σ_{i,j: X_ij > 0} f(X_ij) (w_i · w̃_j + b_i + b̃_j − log X_ij)²

f(x) = (x / x_max)^α  if x < x_max,  else 1          (paper: x_max = 100, α = 3/4)
```

f gives rare, noisy pairs little weight and caps the weight of very frequent pairs. Zero counts are skipped, which also avoids log 0. In GloVe, X is built with each pair weighted by 1/δ, δ being the distance between the two words. The paper trains with AdaGrad and uses w_i + w̃_i as the final vector. The gradient of one term, with e = w_i · w̃_j + b_i + b̃_j − log X_ij, is ∂/∂w_i = 2 f(X_ij) e w̃_j, ∂/∂w̃_j = 2 f(X_ij) e w_i, and 2 f(X_ij) e for each bias.

### Evaluating embeddings

- **Similarity** is the cosine cos(a, b) = a · b / (‖a‖ ‖b‖), so vector length (which grows with frequency) does not matter.
- **Analogies** a : b :: c : ? are answered by **3CosAdd**: the word d, other than a, b and c, whose normalized vector has the largest cosine with b̂ − â + ĉ (the hats mean unit length). The name is from Levy and Goldberg ([2014b](#references)).

Both are proxies. The real test of an embedding is whether it helps the task you train it for.

## Build it

The code lives in [`src/skipgram_glove.py`](src/skipgram_glove.py). We cannot download a real corpus or real vectors, so we generate text whose structure we know. Sentences about eight people (king, queen, prince, princess, man, woman, boy, girl) mention their gender through pronouns, their rank through homes and objects (palace or cottage, throne or chair), and their age through activities (school or work). Sentences about eight countries mention their capitals and languages. Ten percent of attribute words are deliberately "wrong" (a man in a palace), because real text is never perfectly regular. If the embeddings capture the structure, analogies like king : queen :: man : woman and france : paris :: japan : tokyo should come out.

### Step 1: corpus and vocabulary

```python
import numpy as np
from skipgram_glove import make_corpus, Vocab

sentences = make_corpus(n_sentences=20000, seed=0)
for s in sentences[:5]:
    print(" ".join(s))
vocab = Vocab(sentences)
encoded = vocab.encode(sentences)                  # each sentence as an array of word ids
print(len(vocab), "words,", sum(len(s) for s in sentences), "tokens")
print("most frequent:", vocab.words[:6], vocab.counts[:6])
```

Expected output:

```text
people in japan speak spanish
paris is a big city
we ate japanese food in tokyo
the mayor of moscow speaks german
he was born in egypt
91 words, 114969 tokens
most frequent: ['the', 'in', 'of', 'to', 'a', 'is'] [14387  5390  3587  3550  3417  2742]
```

### Step 2: training pairs, noise and subsampling

With window b = 2 and no randomness, every word is paired with up to two neighbours on each side:

```python
from skipgram_glove import skipgram_pairs, noise_distribution, keep_probability

sent = vocab.encode([["the", "king", "sat", "on", "his", "throne"]])
pairs = skipgram_pairs(sent, window=2)
print(len(pairs), "pairs; those with center 'sat':",
      [vocab.words[c] for w, c in pairs if vocab.words[w] == "sat"])

pn = noise_distribution(vocab.counts)
keep = keep_probability(vocab.counts, t=1e-3)
for w in ["the", "king", "throne"]:
    i = vocab.index[w]
    f = vocab.counts[i] / vocab.counts.sum()
    print(f"{w:7s} frequency {f:.4f}  noise prob {pn[i]:.4f}  keep prob {keep[i]:.2f}")
```

Expected output:

```text
18 pairs; those with center 'sat': ['the', 'king', 'on', 'his']
the     frequency 0.1251  noise prob 0.0726  keep prob 0.09
king    frequency 0.0110  noise prob 0.0117  keep prob 0.30
throne  frequency 0.0034  noise prob 0.0049  keep prob 0.54
```

"the" is one token in eight. The 3/4 power lowers its noise probability below its frequency and raises the rare word's; subsampling keeps fewer than one "the" in ten.

### Step 3: the loss and its gradient

This is the heart of word2vec, for a batch of B pairs at once. `np.add.at` adds each row's gradient into the right row of dV or dU, summing when a word appears several times in the batch.

```python
def log_sigmoid(x):
    return -np.logaddexp(0.0, -x)                  # log σ(x) = −log(1 + e^(−x)), no overflow


def sigmoid(x):
    return np.exp(log_sigmoid(x))


def sgns_loss_and_grads(V, U, centers, contexts, negatives):
    v, u_pos, u_neg = V[centers], U[contexts], U[negatives]      # (B, d), (B, d), (B, k, d)
    s_pos = np.einsum("bd,bd->b", v, u_pos)
    s_neg = np.einsum("bkd,bd->bk", u_neg, v)
    loss = -(log_sigmoid(s_pos).sum() + log_sigmoid(-s_neg).sum())
    g_pos, g_neg = sigmoid(s_pos) - 1, sigmoid(s_neg)            # dℓ/ds for each score
    dV, dU = np.zeros_like(V), np.zeros_like(U)
    np.add.at(dV, centers, g_pos[:, None] * u_pos + np.einsum("bk,bkd->bd", g_neg, u_neg))
    np.add.at(dU, contexts, g_pos[:, None] * v)
    np.add.at(dU, negatives.ravel(), (g_neg[:, :, None] * v[:, None, :]).reshape(-1, V.shape[1]))
    return loss, dV, dU
```
Check it against finite differences on a tiny random problem, including repeated words in the batch:

```python
rng = np.random.default_rng(0)
V0, U0 = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
cen, ctx, neg = np.array([0, 1, 0]), np.array([2, 3, 2]), rng.integers(6, size=(3, 4))
loss, dV, dU = sgns_loss_and_grads(V0, U0, cen, ctx, neg)

def numeric_grad(M, h=1e-6):
    G = np.zeros_like(M)
    for idx in np.ndindex(M.shape):
        old = M[idx]
        M[idx] = old + h; up = sgns_loss_and_grads(V0, U0, cen, ctx, neg)[0]
        M[idx] = old - h; down = sgns_loss_and_grads(V0, U0, cen, ctx, neg)[0]
        M[idx] = old
        G[idx] = (up - down) / (2 * h)
    return G

print("max |dV - numeric| < 1e-6:", bool(np.abs(dV - numeric_grad(V0)).max() < 1e-6))
print("max |dU - numeric| < 1e-6:", bool(np.abs(dU - numeric_grad(U0)).max() < 1e-6))
```

Expected output:

```text
max |dV - numeric| < 1e-6: True
max |dU - numeric| < 1e-6: True
```

### Step 4: train skip-gram

`train_sgns` in `src/` wraps this in a loop: each epoch it regenerates the pairs (fresh random windows and subsampling), shuffles them, draws k = 5 negatives per pair, and takes an SGD step per batch of 64 pairs with a learning rate that decays linearly to zero, as word2vec does. Center vectors start small and random, context vectors at zero (also as in word2vec).

```python
from skipgram_glove import train_sgns, nearest, analogy, analogy_accuracy, analogy_questions

V, U, history = train_sgns(encoded, len(vocab), vocab.counts, dim=16, window=5, k=5,
                           epochs=5, lr=0.1, t=1e-3, seed=0)
print("mean loss per pair, by epoch:", np.round(history, 3))
for w in ["king", "paris", "school"]:
    print(f"{w:7s} ->", ", ".join(f"{x} {s:.2f}" for x, s in nearest(V, vocab, w, 3)))
```

Expected output:

```text
mean loss per pair, by epoch: [2.151 1.78  1.705 1.631 1.569]
king    -> woman 0.97, princess 0.96, queen 0.94
paris   -> cairo 0.93, berlin 0.93, madrid 0.92
school  -> toys 0.99, office 0.88, games 0.86
```

At the start the loss per pair is (k + 1) log 2 ≈ 4.16, because every score is 0 and σ(0) = 1/2. The nearest neighbours of "king" are other people, of "paris" other capitals. The cosines are all high because the vectors of one kind of word share a big common component (they appear in the same templates). Analogies look at the *differences*, which is where the attributes live:

```python
for a, b, c in [("man", "king", "woman"), ("boy", "girl", "prince"), ("france", "paris", "japan"),
                ("rome", "italian", "berlin")]:
    print(f"{a} : {b} :: {c} : {analogy(V, vocab, a, b, c)}")
questions = analogy_questions()
print(len(questions), "analogy questions; accuracy with V:", round(analogy_accuracy(V, vocab), 3),
      " with V + U:", round(analogy_accuracy(V + U, vocab), 3))
```

Expected output:

```text
man : king :: woman : queen
boy : girl :: prince : princess
france : paris :: japan : tokyo
rome : italian :: berlin : german
184 analogy questions; accuracy with V: 0.804  with V + U: 0.957
```

The question set contains every analogy among the people that changes exactly one attribute (king : queen :: prince : princess, man : boy :: queen : princess, ...) and every country : capital and capital : language pair of pairs. Adding the context vectors, as Levy, Goldberg and Dagan ([2015](#references)) suggest and GloVe does, helps here.

### Step 5: skip-gram approximates shifted PMI

Test the derivation. Train without subsampling (so the pair counts are predictable), with more dimensions so the vectors can come closer to the optimum, then compare each learned dot product u_c · v_w with x* = log [ #(w, c) / (k #(w) P_n(c)) ]. The expected pair counts under the dynamic window weight a pair at distance δ by (b − δ + 1)/b.

```python
from skipgram_glove import cooccurrence_matrix, sgns_optimum

small = encoded[:6000]
V32, U32, _ = train_sgns(small, len(vocab), vocab.counts, dim=32, window=5, k=5, epochs=5,
                         lr=0.1, t=None, seed=0)
X_pairs = cooccurrence_matrix(small, len(vocab), window=5, weighting="dynamic")
x_star = sgns_optimum(X_pairs, vocab.counts, k=5)
learned = V32 @ U32.T
frequent = X_pairs >= 20                               # pairs seen often enough to be learned well
print(frequent.sum(), "frequent pairs; correlation of u_c . v_w with x*:",
      round(np.corrcoef(learned[frequent], x_star[frequent])[0, 1], 3))
print("mean |u_c . v_w - x*|:", round(np.abs(learned - x_star)[frequent].mean(), 3))
```

Expected output:

```text
1318 frequent pairs; correlation of u_c . v_w with x*: 0.971
mean |u_c . v_w - x*|: 0.155
```

The network never saw a count, yet its dot products line up with the log-count formula. Prediction-based and count-based embeddings are two routes to factorizing nearly the same matrix.

### Step 6: PPMI and SVD

```python
from skipgram_glove import ppmi, svd_embeddings

X = cooccurrence_matrix(encoded, len(vocab), window=5)
M = ppmi(X)
print("PPMI matrix", M.shape, f"{(M > 0).mean():.0%} positive")
E_svd = svd_embeddings(M, dim=16)
print("king ->", ", ".join(f"{x} {s:.2f}" for x, s in nearest(E_svd, vocab, "king", 3)))
print("analogy accuracy, PPMI + SVD:", round(analogy_accuracy(E_svd, vocab), 3))
```

Expected output:

```text
PPMI matrix (91, 91) 19% positive
king -> boy 1.00, prince 0.99, man 0.99
analogy accuracy, PPMI + SVD: 0.707
```

### Step 7: GloVe

The weighting and the AdaGrad loop are short. AdaGrad divides each parameter's step by the root of the sum of its squared past gradients, so parameters with large or frequent gradients take smaller steps ([8.8](../../08-deep-learning-core/08-optimizers/README.md)).

```python
from skipgram_glove import glove_weight, glove_loss_and_grads

def train_glove(X, dim=16, epochs=500, lr=0.2, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    params = [(rng.random((n, dim)) - 0.5) / dim, (rng.random((n, dim)) - 0.5) / dim,
              np.zeros(n), np.zeros(n)]                      # W, W~, b, b~
    sq = [np.ones_like(p) for p in params]                   # AdaGrad accumulators
    history = []
    for _ in range(epochs):
        J, *grads = glove_loss_and_grads(*params, X)          # full batch: every nonzero X_ij
        for p, g, h in zip(params, grads, sq):
            h += g ** 2
            p -= lr * g / np.sqrt(h)
        history.append(J)
    return params[0] + params[1], history

print("f(x) for x = 1, 10, 100, 1000:", glove_weight(np.array([1, 10, 100, 1000.0])).round(3))
X_glove = cooccurrence_matrix(encoded, len(vocab), window=5, weighting="harmonic")
E_glove, J_history = train_glove(X_glove)
print(f"GloVe loss: {J_history[0]:.0f} at the start, {J_history[-1]:.1f} after 500 epochs")
print("king ->", ", ".join(f"{x} {s:.2f}" for x, s in nearest(E_glove, vocab, "king", 3)))
print("analogy accuracy, GloVe:", round(analogy_accuracy(E_glove, vocab), 3))
```

Expected output:

```text
f(x) for x = 1, 10, 100, 1000: [0.032 0.178 1.    1.   ]
GloVe loss: 32939 at the start, 8.2 after 500 epochs
king -> man 0.89, prince 0.85, the 0.85
analogy accuracy, GloVe: 0.94
```

The third neighbour of "king" is "the", which is not a person. GloVe's final vector w + w̃ keeps a large frequency component, and "the" co-occurs with every person noun, so it lands near all of them. Subtracting the mean vector removes much of this effect (the top five neighbours then no longer include "the"); excluding very frequent words from the neighbour list is the other common fix.

On this corpus GloVe and SGNS with V + U both get most analogies right, and plain PPMI + SVD does worse. That ordering is specific to this small, artificial corpus and these settings. On real benchmarks the gap between well-tuned methods is small, and Levy, Goldberg and Dagan ([2015](#references)) found that much of it comes from hyperparameters (window, subsampling, adding context vectors), not from the algorithm.

### Step 8: songs as words (item2vec)

Nothing in skip-gram needs the "words" to be words. Replace sentences by **playlists** (or shopping baskets, or click sessions) and words by songs, and the same training gives every song a vector, so that songs that appear in the same playlists end up close. This is item2vec ([Barkan and Koenigstein 2016](#references)). One change matters: a playlist has no meaningful order, so the window should cover the whole playlist ("these songs were in the same session"), not two words on each side.

We generate 2,000 synthetic playlists from 8 latent genres (500 songs, 16 of them cross-genre hits that any playlist may contain). A playlist takes most songs from one genre and, half of the time, a second genre. The generator is in [`src/item2vec_playlists.py`](src/item2vec_playlists.py). We hold out 300 playlists to test, train on the other 1,700, and evaluate in two ways. **Genre purity** asks what share of a song's ten nearest neighbours has the same genre, compared with picking ten songs at random. **Leave-last-out hit@10** hides the last song of a test playlist, ranks all other songs by the cosine to the mean vector of the visible ones, and counts a hit if the hidden song is in the top ten. We compare with two baselines: global popularity, and an item-based nearest-neighbour recommender in the style of [6.18](../../06-classical-ml/18-recommender-systems/README.md), scoring each song by its summed cosine similarity (over training playlists) to the visible songs.

```python
from item2vec_playlists import (chance_purity, genre_purity, hit_at_k, make_playlists,
                                next_song_scores_embedding, next_song_scores_knn, song_index)
from skipgram_glove import Vocab, train_sgns

playlists, genre, is_hit = make_playlists(n_playlists=2000, seed=0)
test_lists, train_lists = playlists[:300], playlists[300:]
pl_vocab = Vocab(train_lists)
Vp, Up, hist = train_sgns(pl_vocab.encode(train_lists), len(pl_vocab), pl_vocab.counts, dim=32, window=20,
                          k=10, epochs=4, lr=0.2, t=None, seed=0, batch=256)
order = np.array([song_index(w) for w in pl_vocab.words])    # row i of Vp is song order[i]
song_vecs = np.zeros((500, 32)); song_vecs[order] = Vp + Up
print("mean loss per pair, by epoch:", np.round(hist, 3))

seeds = np.flatnonzero(~is_hit)[::5]                          # every fifth non-hit song as a seed
print(f"genre purity of the top-10 neighbours: {genre_purity(song_vecs, genre, seeds):.3f}"
      f"   (random songs: {chance_purity(genre, seeds):.3f})")
seed_song = int(seeds[0])
unit = song_vecs / np.linalg.norm(song_vecs, axis=1, keepdims=True)
near = np.argsort(-(unit @ unit[seed_song]))[1:6]
print(f"song {seed_song:03d} is genre {genre[seed_song]}; nearest songs: {[(int(j), int(genre[j])) for j in near]}")

playlist_matrix = np.zeros((len(train_lists), 500))
for i, p in enumerate(train_lists):
    playlist_matrix[i, [song_index(w) for w in p]] = 1
tests = [[song_index(w) for w in p] for p in test_lists]
popularity = playlist_matrix.sum(axis=0)
print(f"hit@10  popularity {hit_at_k(lambda c: popularity, tests):.3f}"
      f" | item kNN {hit_at_k(lambda c: next_song_scores_knn(playlist_matrix, c), tests):.3f}"
      f" | item2vec {hit_at_k(lambda c: next_song_scores_embedding(song_vecs, c), tests):.3f}")
```

```text
mean loss per pair, by epoch: [3.092 2.809 2.634 2.51 ]
genre purity of the top-10 neighbours: 1.000   (random songs: 0.125)
song 000 is genre 0; nearest songs: [(2, 0), (1, 0), (10, 0), (5, 0), (4, 0)]
hit@10  popularity 0.037 | item kNN 0.373 | item2vec 0.303
```

The neighbours of a seed song are all from its genre (random songs would match about one time in eight, the share of the catalogue in a genre), and the hidden song is found far more often than by popularity. On this dense little catalogue the item-kNN recommender, which uses the playlist co-occurrences directly, is still the stronger of the two; item2vec compresses each song into 32 numbers and the mean of the context vectors blurs a playlist that mixes two genres. Its advantages show at scale: a vector per song is cheap to store and to search with an approximate-nearest-neighbour index, and it generalises to songs with few playlists, where a nearest-neighbour table is almost empty.

Three points to keep in mind:

- **Window size is a modelling choice.** For text, two words on each side is "syntax and local meaning". For playlists or baskets, the window should cover everything that was consumed together, so that all pairs in the session are positives.
- **Cold start.** A song that is in no playlist has no vector. item2vec cannot embed it; content features (audio, text) are needed for that, as in the two-tower models of 6.18.
- **Two-stage recommenders.** The embeddings are the *candidate generation* stage: retrieve a few hundred nearby songs per user from an index, then rerank them with a richer model (see [6.18](../../06-classical-ml/18-recommender-systems/README.md)).

## Use it

PyTorch has no word2vec, but it has every part. `nn.Embedding` is a lookup table of rows, the same as indexing `V[centers]`, and autograd produces the gradients. Run one batch through both versions:

```python
import torch
from torch import nn

torch.manual_seed(0)
n_words, d = len(vocab), 8
emb_in, emb_out = nn.Embedding(n_words, d), nn.Embedding(n_words, d)
rng = np.random.default_rng(1)
cen, ctx = skipgram_pairs(encoded[:50], window=2)[:32].T
neg = rng.choice(n_words, size=(32, 5), p=pn)

c_t, x_t, n_t = (torch.from_numpy(a) for a in (cen, ctx, neg))
v = emb_in(c_t)
pos_score = (emb_out(x_t) * v).sum(-1)
neg_score = torch.einsum("bkd,bd->bk", emb_out(n_t), v)
# BCE with label 1 for real pairs, 0 for noise: −log σ(s) and −log(1 − σ(s)) = −log σ(−s)
loss_t = (nn.functional.binary_cross_entropy_with_logits(pos_score, torch.ones(32), reduction="sum")
          + nn.functional.binary_cross_entropy_with_logits(neg_score, torch.zeros(32, 5), reduction="sum"))
loss_t.backward()

loss_np, dV_np, dU_np = sgns_loss_and_grads(emb_in.weight.detach().double().numpy(),
                                            emb_out.weight.detach().double().numpy(), cen, ctx, neg)
print(f"loss: torch {loss_t.item():.4f}, ours {loss_np:.4f}")
grad_diff = max(np.abs(emb_in.weight.grad.numpy() - dV_np).max(), np.abs(emb_out.weight.grad.numpy() - dU_np).max())
print("max grad difference < 1e-5:", bool(grad_diff < 1e-5))
```

Expected output:

```text
loss: torch 216.6331, ours 216.6331
max grad difference < 1e-5: True
```

The two agree to float32 precision. In PyTorch the whole model is two embedding tables and a binary cross-entropy loss; with `nn.Embedding(..., sparse=True)` and `torch.optim.SparseAdam` it scales to large vocabularies.

For the count route, scikit-learn's randomized `TruncatedSVD` finds the same top singular values as the exact NumPy SVD:

```python
from sklearn.decomposition import TruncatedSVD

svd = TruncatedSVD(n_components=16, n_iter=10, random_state=0).fit(M)
exact = np.linalg.svd(M, compute_uv=False)[:16]
print("top singular values, sklearn:", svd.singular_values_[:4].round(3))
print("top singular values, numpy:  ", exact[:4].round(3))
print("max relative difference over 16 < 1e-6:", bool(np.abs(svd.singular_values_ / exact - 1).max() < 1e-6))
```

Expected output:

```text
top singular values, sklearn: [26.349 19.283 15.873 15.541]
top singular values, numpy:   [26.349 19.283 15.873 15.541]
max relative difference over 16 < 1e-6: True
```

For real work the standard tool is gensim, which implements word2vec in optimized C and reads pretrained vectors. It is not installed for this book, so this block is optional and does not run:

```python
# no-run
# pip install gensim
from gensim.models import Word2Vec

model = Word2Vec(sentences, vector_size=16, window=5, sg=1, negative=5, sample=1e-3,
                 min_count=1, epochs=5, seed=0, workers=1)
print(model.wv.most_similar("king", topn=3))
print(model.wv.most_similar(positive=["king", "woman"], negative=["man"], topn=1))
```

The same idea with gensim, as optional code that does not run in the book. Note the large window and the many negatives, which are the usual item2vec settings:

```python
# no-run
from gensim.models import Word2Vec

songs = Word2Vec(playlists, vector_size=32, window=20, negative=50, min_count=1, sg=1, epochs=5, workers=1, seed=0)
print(songs.wv.most_similar("song017", topn=5))
```

Pretrained vectors (the original GoogleNews word2vec vectors, GloVe trained on Wikipedia and Common Crawl, fastText) are large downloads. As of 2026, most applications that need text embeddings use contextual ones from a Transformer instead ([12.5](../../12-llms/05-training-embedding-models/README.md)), but static vectors remain a strong, cheap baseline and the clearest place to see how embeddings work.

## Common mistakes

- **Comparing vectors with the dot product instead of the cosine.** Frequent words have longer vectors, so dot-product neighbours of every word drift toward "the". Normalize first.
- **Forgetting to exclude the question words in analogies.** For king − man + woman the closest vector is very often "king" itself. 3CosAdd must skip a, b and c; reported accuracies assume it does.
- **Ignoring frequent words.** Without subsampling or a smaller weight, pairs with "the" dominate training and the vectors mostly learn how often a word appears next to "the". Subsample them (word2vec) or cap their weight (GloVe's f).
- **Treating a famous analogy as proof of meaning.** Analogy benchmarks are a narrow proxy, and the 3CosAdd result depends on excluding the inputs. Embeddings also encode social biases from their text: Bolukbasi et al. ([2016](#references)) found man : computer programmer :: woman : homemaker in the GoogleNews vectors. Measure on your task and audit for bias.
- **Expecting one vector to handle every sense.** "bank" gets one vector that mixes river and money. Static embeddings cannot tell senses apart, and words never seen in training get no vector at all (fastText's subword vectors, [Bojanowski et al. 2017](#references), fix the second problem; contextual Transformer embeddings fix both).

## Summary

- A word embedding maps each word to a dense d-dimensional vector so that words in similar contexts get similar vectors (the distributional hypothesis).
- Skip-gram with negative sampling is logistic regression on (word, context) pairs against k noise pairs: ℓ = −log σ(u_c · v_w) − Σ log σ(−u_n · v_w), with noise ∝ count^(3/4) and subsampling of frequent words.
- At its optimum u_c · v_w = log [ #(w, c) / (#(w) P_n(c)) ] − log k, a shifted PMI: SGNS implicitly factorizes a count matrix (Levy and Goldberg 2014).
- GloVe fits w_i · w̃_j + b_i + b̃_j to log X_ij by least squares weighted with f(x) = min(1, (x / 100)^(3/4)); PPMI + SVD is the direct linear-algebra version.
- Evaluate with cosine neighbours and 3CosAdd analogies, then with the downstream task; watch for bias, polysemy and unseen words.
- Skip-gram works on any "sentences" of items: playlists, baskets or click sessions with a whole-session window give item2vec, the candidate-generation stage of a recommender.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Harris, Z. S. (1954). Distributional structure. *Word*, 10(2–3), 146–162. https://doi.org/10.1080/00437956.1954.11659520
- Firth, J. R. (1957). A synopsis of linguistic theory, 1930–1955. In *Studies in Linguistic Analysis*, 1–32. Blackwell, Oxford.
- Bengio, Y., Ducharme, R., Vincent, P., Jauvin, C. (2003). A neural probabilistic language model. *Journal of Machine Learning Research*, 3, 1137–1155. https://www.jmlr.org/papers/v3/bengio03a.html
- Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013a). Efficient estimation of word representations in vector space. *ICLR 2013 Workshop*. https://arxiv.org/abs/1301.3781
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., Dean, J. (2013b). Distributed representations of words and phrases and their compositionality. *NeurIPS 2013*. https://arxiv.org/abs/1310.4546
- Mikolov, T., Yih, W., Zweig, G. (2013). Linguistic regularities in continuous space word representations. *NAACL-HLT 2013*, 746–751. https://aclanthology.org/N13-1090/
- Pennington, J., Socher, R., Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP 2014*, 1532–1543. https://doi.org/10.3115/v1/D14-1162
- Levy, O., Goldberg, Y. (2014). Neural word embedding as implicit matrix factorization. *NeurIPS 2014*. https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization
- Levy, O., Goldberg, Y. (2014b). Linguistic regularities in sparse and explicit word representations. *CoNLL 2014*, 171–180. https://doi.org/10.3115/v1/W14-1618
- Levy, O., Goldberg, Y., Dagan, I. (2015). Improving distributional similarity with lessons learned from word embeddings. *Transactions of the ACL*, 3, 211–225. https://doi.org/10.1162/tacl_a_00134
- Bolukbasi, T., Chang, K.-W., Zou, J., Saligrama, V., Kalai, A. (2016). Man is to computer programmer as woman is to homemaker? Debiasing word embeddings. *NeurIPS 2016*. https://arxiv.org/abs/1607.06520
- Bojanowski, P., Grave, E., Joulin, A., Mikolov, T. (2017). Enriching word vectors with subword information. *Transactions of the ACL*, 5, 135–146. https://doi.org/10.1162/tacl_a_00051
- Jurafsky, D., Martin, J. H. *Speech and Language Processing*, 3rd ed. draft, Chapter 6, "Vector Semantics and Embeddings". https://web.stanford.edu/~jurafsky/slp3/
- Barkan, O., Koenigstein, N. (2016). Item2vec: neural item embedding for collaborative filtering. *IEEE MLSP 2016*. https://arxiv.org/abs/1603.04259
