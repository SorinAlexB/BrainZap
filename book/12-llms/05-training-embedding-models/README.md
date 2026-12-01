# 12.5 Training embedding models with contrastive learning

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.3 Encoder models: BERT](../03-encoder-models-bert/README.md), [12.4 Fine-tuning encoders](../04-fine-tuning-encoders/README.md), [9.6 Embeddings and representation learning](../../09-architectures/06-embeddings-and-representation-learning/README.md)
>
> You will be able to: train a sentence-embedding model with in-batch negatives, write the multiple-negatives ranking loss and check it against a slow reference, explain how batch size, temperature and hard negatives change what the model learns, and measure retrieval with recall@k.

**Origin.** Siamese networks, one network applied to two inputs and trained so that matching inputs get close outputs, were introduced for signature verification by [Bromley et al. (1993)](#references). [Hadsell, Chopra and LeCun (2006)](#references) gave the pairwise contrastive loss and [Schroff et al. (2015)](#references) the triplet loss for face embeddings. Using the other examples in a batch as negatives came to text through [Henderson et al. (2017)](#references) (response suggestion), and its normalised form is the InfoNCE loss of [van den Oord et al. (2018)](#references). [Reimers and Gurevych (2019)](#references) applied a siamese BERT with pooling to sentences (Sentence-BERT), the pattern behind today's embedding models.

## Why this matters

Search, retrieval-augmented generation ([Part 13](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)), deduplication and clustering ([12.6](../06-topic-modeling/README.md)) all rest on one object: a vector for a text such that "means the same" becomes "points the same way". An encoder pretrained with masked-language modelling does not give you that. As [12.3](../03-encoder-models-bert/README.md) showed, its vectors know that `soup` and `broth` belong to the same topic, but nothing in the pretraining asks them to place a *whole sentence* near its paraphrase and far from a similar-looking sentence about something else. The training that does is short, needs only pairs, and is simple enough to write in a dozen lines. If you can write it, you can debug it when your retrieval system returns near-misses ([Alammar and Grootendorst 2024](#references), chapter 10).

## Intuition

Take a batch of B sentence pairs (anchor, positive): a sentence and a paraphrase of it. Encode all 2B texts. The B anchors and the B positives give a B × B table of similarities. Row i, column i is a true pair and should be the largest entry of its row; every other entry in the row is a pair we *know* is wrong, because column j was written for a different anchor. Those are free negatives. Training makes each row a classification problem: "which of these B candidates is mine?"

```mermaid
flowchart LR
    A["anchors a1 .. aB"] --> E1["encoder (shared weights)"]
    P["positives p1 .. pB"] --> E2["encoder (same weights)"]
    E1 --> S["B x B cosine table<br/>diagonal = true pairs"]
    E2 --> S
    S --> L["softmax over each row,<br/>cross-entropy with the diagonal"]
    HN["extra hard negatives<br/>n1 .. nB"] -.-> E2
```

The negatives define what the model must be able to tell apart. If a batch is drawn at random from a language with four topics, three quarters of the negatives come from another topic, and coarse features such as topic go a long way. To separate a sentence from a near-copy with one word changed, the model must see such near-copies as negatives: either through large batches (more chances) or through **hard negatives** chosen to be similar. This chapter measures both effects.

Our task is paraphrase retrieval in the synthetic language of [12.3](../03-encoder-models-bert/README.md). The paraphrase of a sentence replaces every content word with its synonym, so the pair shares no content word: `the hot soup boils the pan` and `the warm broth simmers the pot`. A word-overlap search finds nothing, and the model must learn that `soup` and `broth` are interchangeable *and* that the rest of the words still identify the sentence.

## The idea, precisely

**Embedding.** The encoder produces one vector per token. We average the vectors of non-padding tokens (mean pooling) and then divide by the Euclidean norm (L2 normalisation), so every sentence embedding u has ‖u‖ = 1. The dot product of two such vectors is their cosine similarity, a number in [−1, 1].

**Multiple-negatives ranking loss (InfoNCE).** Let aᵢ be the embeddings of B anchors and pⱼ the embeddings of their positives, sᵢⱼ = aᵢ · pⱼ, and T > 0 the temperature. Then

```text
L = -(1/B) Σᵢ log [ exp(sᵢᵢ / T) / Σⱼ exp(sᵢⱼ / T) ]
```

This is cross-entropy where the "logits" of anchor i are sᵢ₁/T … sᵢB/T and the correct class is i. Two reference points: if all embeddings coincide, every sᵢⱼ is equal and L = ln B; if every positive is much closer to its anchor than to any other candidate, L → 0. Extra candidates (hard negatives) simply add columns: the table becomes B × (B + H) and the correct class of row i is still i. The *symmetric* variant also classifies each positive against all anchors and averages the two directions (CLIP uses this).

**What the gradient does.** Write pᵢⱼ = softmax over j of sᵢⱼ/T. Differentiating the cross-entropy with respect to the score gives

```text
∂L / ∂sᵢⱼ = (pᵢⱼ - δᵢⱼ) / (B·T)
```

For the true pair (j = i) the gradient is −(1 − pᵢᵢ)/(B·T): pull together, with a weight that fades as the model becomes confident. For a wrong pair it is +pᵢⱼ/(B·T): push apart, with a weight equal to the probability the model currently gives that wrong candidate. Easy negatives have pᵢⱼ ≈ 0 and contribute almost nothing; the loss is dominated by the confusable ones. A small T sharpens the softmax, so the hardest negatives take an even larger share; a large T spreads the weight over all of them. This is why batch size, hard negatives and temperature interact.

**Lower bound on information.** [van den Oord et al. (2018)](#references) show that with N − 1 negatives the InfoNCE loss satisfies I(anchor; positive) ≥ ln N − L. The loss cannot go below zero, so a batch of N can certify at most ln N nats: another reason larger batches (more negatives) give a finer signal.

**Older losses.** The pairwise contrastive loss takes a pair and a label y (1 matching, 0 not) and minimises y·d² + (1−y)·max(0, m − d)², with d = ‖u − v‖ and margin m. The triplet loss takes (anchor, positive, negative) and minimises max(0, ‖a − p‖ − ‖a − n‖ + m) (FaceNet uses squared distances; PyTorch's `TripletMarginLoss` uses plain distances, as we do). Each uses one negative per anchor, whereas the ranking loss uses B − 1 for the price of encoding B pairs.

**Evaluation.** For Q queries with one correct document each, **recall@k** is the fraction of queries whose correct document is among the k nearest documents; **mean reciprocal rank (MRR)** averages 1/rank of the correct document. Both need a gallery much larger than the number of correct answers to be meaningful: with 1,000 candidates, random guessing gives recall@1 = 0.001.

**Why a bi-encoder at all.** A cross-encoder reads the two sentences together and outputs one score, which is accurate but cannot be reused: comparing every pair among n sentences needs n(n - 1)/2 forward passes, about 50 million for n = 10,000 (Reimers and Gurevych report roughly 65 hours for this on one GPU). A bi-encoder encodes each sentence once, n passes in all, and the pairs then cost only dot products. The price is that the two sentences never see each other inside the network, so the training objective has to put the comparison into the geometry of the vectors.

**Objectives built from labelled sentence pairs.** Natural-language-inference data gives each premise a sentence it entails, one it contradicts and one that is neutral. Three ways to use such labels, with u and v the embeddings of the two sentences:

- *Softmax (classification) objective.* Feed the concatenation [u; v; |u - v|] (width 3d) to a linear layer with three outputs and train with cross-entropy. The classifier is thrown away afterwards; only the encoder is kept, and the training signal forces it to place entailed and contradicted sentences in different regions.
- *Cosine-similarity objective.* Map the labels to numbers (entailment 1, the rest 0, or a graded score for similarity data) and minimise the mean squared error between cos(u, v) and that number.
- *Multiple-negatives ranking on triplets.* Use (premise, entailment, contradiction) as (anchor, positive, hard negative) in the loss above. This is the contrastive route and it reuses everything in Steps 1 to 5.

A cross-encoder can also act as a teacher: *MarginMSE* trains the bi-encoder so that its score gap sim(q, d+) - sim(q, d-) matches the teacher's gap, which transfers a graded signal without needing the labels to be 0 or 1.

**Evaluating with graded similarity (STS).** A semantic-textual-similarity set holds sentence pairs with a gold similarity score. We embed both sentences, compute the cosine, and report the correlation between cosines and gold scores: Pearson (linear) and Spearman (the Pearson correlation of the ranks, so only the ordering matters). Spearman is the usual headline number.

**One score is not enough (MTEB).** The Massive Text Embedding Benchmark (Muennighoff et al., 2023) scores one model on many datasets grouped into task families: classification, clustering, pair classification, reranking, retrieval, semantic textual similarity, summarisation and bitext mining, in many languages. Each family measures a different use. Classification trains a light classifier on frozen vectors; clustering runs k-means and compares it with labels; retrieval ranks a corpus for each query. Reading the leaderboard well means looking at the column for your task rather than the average, and then at size, vector dimension, maximum input length and speed, which the score does not show. Also remember that public benchmark data may have leaked into a model's training set, so test on a sample of your own data.

## Build it

The code is in [`src/contrastive_embed.py`](src/contrastive_embed.py). It reuses the encoder and the language of [12.3](../03-encoder-models-bert/README.md).

### Step 1: paraphrase pairs and an evaluation set

`make_pairs` draws sentences and writes their all-synonym paraphrases. Sentences are distinct up to paraphrase (otherwise a query could have two correct documents), and the test set is built to share no sentence with training: the model has seen every *word* in training but never a test *sentence*.

```python
import torch
from contrastive_embed import (BertConfig, Encoder, SentenceEncoder, WordVocab, canonical, embed, encode_all,
                               info_nce, info_nce_reference, info_nce_symmetric, make_pairs, mean_reciprocal_rank,
                               mine_hard_negatives, recall_at_k, token_overlap_embed, train_contrastive)

vocab = WordVocab()
train_pairs = make_pairs(1000, seed=0)
test_pairs = make_pairs(1000, seed=1, exclude={canonical(p[0]) for p in train_pairs})
for anchor, positive, topic in train_pairs[:3]:
    print(" ".join(anchor), "|", " ".join(positive))
train_a, train_b, _ = encode_all(train_pairs, vocab)
test_a, test_b, test_t = encode_all(test_pairs, vocab)

# Baselines on the 1000-document gallery: word overlap, and a randomly initialised encoder.
cfg = BertConfig(vocab_size=len(vocab), max_len=12, d_model=64, n_heads=4, n_layers=2)
def fmt(r): return " ".join(f"recall@{k} {v:.3f}" for k, v in r.items())
print("word overlap     :", fmt(recall_at_k(token_overlap_embed(test_a, len(vocab)), token_overlap_embed(test_b, len(vocab)))))
torch.manual_seed(0)
untrained = SentenceEncoder(Encoder(cfg))
print("untrained encoder:", fmt(recall_at_k(embed(untrained, test_a), embed(untrained, test_b))))
```

```text
the tune tapes near the quiet album | the song records near the soft record
the chilly sky freezes the forecast | the cold heavens chills the prediction
the dark tempest drops the wind | the gloomy storm falls the gale
word overlap     : recall@1 0.000 recall@5 0.000 recall@10 0.000
untrained encoder: recall@1 0.003 recall@5 0.013 recall@10 0.034
```

Random guessing gives recall@1 = 0.001. Word overlap finds nothing (0.000, with ties counted against the query): the only words a sentence shares with its paraphrase are function words and fillers, and every candidate has those too. An untrained encoder is barely above random.

### Step 2: the loss, and a check against a slow reference

```python
torch.manual_seed(0)
a = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
p = torch.nn.functional.normalize(a + 0.5 * torch.randn(6, 8), dim=-1)     # noisy copies: positives
h = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)               # three extra hard negatives

fast = info_nce(a, p, temperature=0.05).item()
slow = info_nce_reference(a, p, temperature=0.05)
print(f"vectorised {fast:.6f}   loops in float64 {slow:.6f}")

cand = torch.cat([p, h])                          # B x (B + H) table, correct column of row i is still i
print(f"with 3 hard negatives: {info_nce(a, cand, 0.05).item():.6f} vs {info_nce_reference(a, cand, 0.05):.6f}")

same = torch.ones(5, 8) / 8 ** 0.5                # every embedding identical: all scores equal
print(f"identical embeddings: loss {info_nce(same, same).item():.4f}, ln 5 = {torch.log(torch.tensor(5.0)).item():.4f}")
print(f"symmetric loss {info_nce_symmetric(a, p).item():.4f}  (average of both directions)")
```

```text
vectorised 0.714164   loops in float64 0.714164
with 3 hard negatives: 0.729692 vs 0.729692
identical embeddings: loss 1.6094, ln 5 = 1.6094
symmetric loss 0.6082  (average of both directions)
```

The vectorised loss is one matrix product and a cross-entropy; the reference is two nested Python loops with a hand-written log-sum-exp. They agree, including with extra columns, and the equal-embedding case gives ln B as derived.

Check the gradient formula too. PyTorch's autograd on the scores should match (p − δ)/(B·T):

```python
scores = (a @ p.T).clone().requires_grad_(True)
T = 0.5
loss = torch.nn.functional.cross_entropy(scores / T, torch.arange(6))
loss.backward()
manual = (torch.softmax(scores.detach() / T, dim=1) - torch.eye(6)) / (6 * T)
print("autograd matches the formula:", (scores.grad - manual).abs().max().item() < 1e-6)
```

```text
autograd matches the formula: True
```

### Step 3: train with in-batch negatives

`train_contrastive` samples a batch of pairs, encodes anchors and positives with the *same* encoder (that is the siamese part), and minimises `info_nce`. Batch 64 and 200 steps take a few seconds. Note that this encoder starts from random weights, not from the pretrained encoder of [12.3](../03-encoder-models-bert/README.md) and [12.4](../04-fine-tuning-encoders/README.md). That suffices here because the 1,000 training pairs cover every synonym pair of the toy language, so the pairs alone teach synonymy; with real text you would start from a pretrained encoder, because no set of pairs covers a language.

```python
torch.manual_seed(0)
model = SentenceEncoder(Encoder(cfg))
losses = train_contrastive(model, train_a, train_b, steps=200, batch=64, temperature=0.05)
print(f"loss: first step {losses[0]:.2f} (ln 64 = 4.16), last 20 steps {sum(losses[-20:]) / 20:.3f}")
qa, qb = embed(model, test_a), embed(model, test_b)
print("test:", fmt(recall_at_k(qa, qb)), f"MRR {mean_reciprocal_rank(qa, qb):.3f}")
```

```text
loss: first step 3.88 (ln 64 = 4.16), last 20 steps 0.031
test: recall@1 0.988 recall@5 1.000 recall@10 1.000 MRR 0.994
```

The model now retrieves the right paraphrase out of 1,000 candidates for nearly every query, from nothing but 1,000 positive pairs and 200 gradient steps. It has learned synonymy (it must, since the pair shares no content word) and word identity at the same time. We can look at what it confuses:

```python
sims = qa @ qb.T
wrong = [i for i in range(len(test_pairs)) if sims[i].argmax() != i][:2]
for i in wrong:
    j = int(sims[i].argmax())
    print("query   :", " ".join(test_pairs[i][0]))
    print("correct :", " ".join(test_pairs[i][1]))
    print("returned:", " ".join(test_pairs[j][1]))
    print()
```

```text
query   : the dark forecast chills the heavens
correct : the gloomy prediction freezes the sky
returned: the dark heavens chills the prediction

query   : the gloomy sky freezes the forecast
correct : the dark heavens chills the prediction
returned: the gloomy prediction freezes the sky
```

Both errors shown return a document built from the right words in the wrong places (`the dark heavens chills the prediction` is returned for the query whose paraphrase is `the gloomy prediction freezes the sky`: the same four concepts, in a different order). Mean pooling averages token vectors, so word order enters only through the position embeddings added at the input, and a model trained for a few hundred steps leans on which words are present. Such near-misses are the confusions the next two steps try to remove.

### Step 4: batch size is the number of negatives

The same 200 steps with different batch sizes. Each row averages two seeds.

```python
import numpy as np

def train_eval(batch, steps=200, hard=False, temperature=0.05, seeds=3, refresh=25):
    out = []
    for s in range(seeds):
        torch.manual_seed(s)
        m = SentenceEncoder(Encoder(cfg))
        train_contrastive(m, train_a, train_b, steps, batch=batch, temperature=temperature, hard=hard, refresh=refresh, seed=s)
        qa, qb = embed(m, test_a), embed(m, test_b)
        r = recall_at_k(qa, qb, (1, 10))
        top1 = (qa @ qb.T).argmax(1)
        topic_ok = (test_t[top1] == test_t).float().mean().item()      # right topic, ignoring which sentence
        out.append((r[1], r[10], topic_ok))
    return np.array(out)                    # one row (recall@1, recall@10, topic@1) per seed

print("batch  negatives/anchor  recall@1  recall@10  top-1 has right topic")
for b in [4, 8, 16, 64]:
    r1, r10, tp = train_eval(b, seeds=2).mean(axis=0)
    print(f"{b:>5}  {b - 1:>16}  {r1:>8.3f}  {r10:>9.3f}  {tp:>21.3f}")
```

```text
batch  negatives/anchor  recall@1  recall@10  top-1 has right topic
    4                 3     0.060      0.330                  0.681
    8                 7     0.414      0.895                  0.917
   16                15     0.937      0.999                  0.993
   64                63     0.991      1.000                  1.000
```

With 3 negatives per anchor the model barely improves on the baselines, and its top-1 result has the right topic only 0.68 of the time (chance is 0.25). A batch of 4 holds fewer than one same-topic negative per anchor on average (3 × 1/4), so the loss rarely asks the model to tell apart two sentences about the same subject. Batches of 16 and 64 contain several same-topic negatives per anchor (about a quarter of the batch), and the finer distinction is learned.

### Step 5: hard negatives

With a small batch we can compensate by choosing the negatives. Every 25 steps `mine_hard_negatives` embeds all training positives with the current model and, for each anchor, picks one of the five most similar positives other than its own. Every batch then carries the hard negative of each of its anchors as extra columns.

```python
hn = mine_hard_negatives(model, train_a[:300], train_b[:300], top=5)
for i in range(2):
    print("anchor   :", " ".join(train_pairs[i][0]))
    print("positive :", " ".join(train_pairs[i][1]))
    print("hard neg :", " ".join(train_pairs[int(hn[i])][1]))
same_topic = sum(train_pairs[i][2] == train_pairs[int(hn[i])][2] for i in range(300)) / 300
print(f"mined negative has the anchor's topic for {same_topic:.2f} of 300 anchors (random pick: about 0.25)")
```

```text
anchor   : the tune tapes near the quiet album
positive : the song records near the soft record
hard neg : the soft keyboard sings the song
anchor   : the chilly sky freezes the forecast
positive : the cold heavens chills the prediction
hard neg : the cold mist chills the heavens
mined negative has the anchor's topic for 0.55 of 300 anchors (random pick: about 0.25)
```

The mined negatives are the candidates this model currently finds closest to the anchor, whatever the reason. After step 3 the model has only been asked to tell paraphrases apart, so closeness reflects shared words and sentence shape more than topic; the printed share shows that about half of them (0.55, against 0.25 for a random pick) come from the anchor's topic. Do they help in training?

```python
print("hard negatives   mean recall@1   min .. max over 4 seeds")
for hard in [False, True]:
    runs = train_eval(8, steps=300, hard=hard, seeds=4)[:, 0]
    print(f"{str(hard):>14}   {runs.mean():>13.3f}   {runs.min():.2f} .. {runs.max():.2f}")
```

```text
hard negatives   mean recall@1   min .. max over 4 seeds
         False           0.429   0.31 .. 0.60
          True           0.528   0.35 .. 0.61
```

On average the hard negatives raise recall@1 at batch 8, but the ranges of the individual runs overlap: a single run of this small experiment cannot tell the two apart, and the table is a hint, not a proof. So treat mined negatives as a tool for when negatives are scarce, and measure them with several seeds on your own data before relying on them. Hard negatives are not free: mining costs a pass over the corpus, and a "hard negative" that is in fact a second correct answer (a *false negative*) pushes the model away from the truth. We built the data so this cannot happen. With real data you must filter, for example by excluding candidates that are too similar to the positive.

A false negative has a measurable floor. If a batch contains the true positive twice for an anchor, the best the loss can do for that row is split the probability evenly:

```python
anchors = torch.eye(3)                                   # three anchors, perfectly matched to three positives
candidates = torch.cat([torch.eye(3), torch.eye(3)[:1]])  # candidate 3 is a duplicate of candidate 0
print("loss without the duplicate:", round(info_nce(anchors, candidates[:3], 0.05).item(), 4))
print("loss with the duplicate   :", round(info_nce(anchors, candidates, 0.05).item(), 4),
      "  (row 0 pays ln 2 = 0.693, averaged over 3 rows: ", round(float(np.log(2) / 3), 4), ")")
```

```text
loss without the duplicate: 0.0
loss with the duplicate   : 0.231   (row 0 pays ln 2 = 0.693, averaged over 3 rows:  0.231 )
```

The loss cannot reach zero, and the gradient keeps pulling the two identical candidates in conflicting directions.

### Step 6: temperature

```python
print("temperature  recall@1  recall@10")
for T in [0.5, 0.2, 0.05, 0.01]:
    r1, r10, _ = train_eval(32, steps=100, temperature=T, seeds=2).mean(axis=0)
    print(f"{T:>11}  {r1:>8.3f}  {r10:>9.3f}")
```

```text
temperature  recall@1  recall@10
        0.5     0.928      1.000
        0.2     0.936      0.999
       0.05     0.971      1.000
       0.01     0.829      0.999
```

Both extremes are worse than the middle. A flat softmax (T = 0.5) gives close candidates only weak separation within 100 steps, and a very sharp one (T = 0.01) puts almost all of the gradient on the one or two hardest negatives; we did not run an ablation to confirm these mechanisms. The middle, 0.05 to 0.2, works best here, and 0.05 is the common default. Sentence-transformers uses T = 0.05 (a scale of 20) in its default ranking loss.

### Step 7: toy NLI data, and the two baselines SBERT warns about

[`src/sbert_objectives.py`](src/sbert_objectives.py) builds a toy inference set in the language of [12.3](../03-encoder-models-bert/README.md). For each premise, the *entailed* sentence is its paraphrase, the *contradicted* sentence swaps the first and last noun (the same words, opposite roles) and the *neutral* sentence is a different one about the same topic. The graded test set pairs a sentence with a paraphrase, a partly edited paraphrase, another sentence of the same topic, or a sentence of another topic; the gold score is the overlap of the two sentences' concepts (Jaccard, counting a word and its synonym as one concept), so a paraphrase scores 1 and unrelated topics score 0.

Two baselines come first. SBERT's authors found that averaging the vectors of a plain pretrained BERT gave sentence embeddings no better than averaged static word vectors. We reproduce both sides: the 12.3 encoder pretrained with masked-language modelling and mean-pooled, and static vectors from a PPMI and SVD factorisation of word co-occurrences (the count-based route of [10.5](../../10-applied-domains/05-word-embeddings/README.md)), averaged over the words.

```python
import copy
import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from bert_mini import MaskedLM, mean_pool, train_mlm
from toy_topics import corpus
from sbert_objectives import (cross_encoder_passes, encode_words, make_nli, make_sts, spearman, sts_scores,
                              static_sentence_embedder, train_nli_objective)

torch.set_num_threads(1)
print("cross-encoder passes for 10,000 sentences:", f"{cross_encoder_passes(10_000):,}", "vs bi-encoder:", 10_000)

pre_sents, _ = corpus(4000, seed=0)
pre_ids = torch.tensor([vocab.encode(s, 12) for s in pre_sents])
torch.manual_seed(0)
mlm = MaskedLM(cfg)
train_mlm(mlm, pre_ids, vocab.mask, [0, 1, 2, 3, 4], steps=800, batch=64, lr=2e-3)
pretrained = mlm.encoder

nli = make_nli(800, seed=0)
nli_ids = {k: encode_words([x[k] for x in nli], vocab) for k in ["premise", "entail", "contra", "neutral"]}
for k in ["premise", "entail", "contra", "neutral"]:
    print(f"{k:8s}", " ".join(nli[0][k]))

sts_a, sts_b, gold = make_sts(600, seed=1)
sts_ai, sts_bi = encode_words(sts_a, vocab), encode_words(sts_b, vocab)
print("gold similarity histogram (quarters):", np.bincount((gold * 4).astype(int)).tolist())


class RawMean(nn.Module):
    """The pretrained encoder with mean pooling and nothing else (not normalised, not trained for similarity)."""
    def __init__(self, enc):
        super().__init__()
        self.encoder = enc

    def forward(self, ids):
        return mean_pool(self.encoder(ids), ids, self.encoder.pad_id)


raw = RawMean(pretrained).eval()
static = static_sentence_embedder(pre_sents, vocab)
print("raw mean-pooled MLM encoder:", {k: round(v, 3) for k, v in sts_scores(raw, sts_ai, sts_bi, gold).items()})
print("averaged static word vectors:", {k: round(v, 3) for k, v in sts_scores(static, sts_ai, sts_bi, gold).items()})
```

```text
cross-encoder passes for 10,000 sentences: 49,995,000 vs bi-encoder: 10000
premise  the loud group composes the album here
entail   the noisy band writes the record here
contra   the loud album composes the group here
neutral  the concert and the keyboard writes today
gold similarity histogram (quarters): [279, 69, 79, 8, 165]
raw mean-pooled MLM encoder: {'spearman': 0.693, 'pearson': 0.497}
averaged static word vectors: {'spearman': 0.697, 'pearson': 0.626}
```

In this toy language the raw encoder and the static vectors land at about the same Spearman correlation, so the original finding that the static vectors win is not reproduced here; what they share is that neither was trained to make cosine mean similarity, which is what the next step fixes.

### Step 8: three objectives on the same budget

Each objective starts from a copy of the pretrained encoder and trains for 150 steps on batches of 48 premises. The softmax head sees [u; v; |u - v|] over three classes; the cosine objective regresses cos(u, v) onto 1 for entailment and 0 otherwise; the ranking objective uses (premise, entailment) as the positive and the contradictions as extra hard-negative columns. First a check that our `spearman` (the Pearson correlation of average ranks) equals SciPy's.

```python
from contrastive_embed import SentenceEncoder

probe = np.arange(len(gold)) ** 0.5
print("our spearman minus scipy:", f"{abs(spearman(gold, probe) - spearmanr(gold, probe)[0]):.1e}")
results, models = {}, {"raw": raw}
for objective in ["softmax", "cosine", "mnr"]:
    m = SentenceEncoder(copy.deepcopy(pretrained))
    losses = train_nli_objective(m, nli_ids, objective, steps=150, seed=0, lr=1e-3)
    models[objective] = m.eval()
    results[objective] = sts_scores(lambda x, m=m: m(x), sts_ai, sts_bi, gold)
    print(f"{objective:8s} loss {losses[0]:.2f} -> {losses[-1]:.3f}   STS Spearman {results[objective]['spearman']:.3f}   Pearson {results[objective]['pearson']:.3f}")
```

```text
our spearman minus scipy: 0.0e+00
softmax  loss 1.09 -> 0.805   STS Spearman 0.784   Pearson 0.613
cosine   loss 0.66 -> 0.168   STS Spearman 0.648   Pearson 0.623
mnr      loss 2.69 -> 0.052   STS Spearman 0.817   Pearson 0.822
```

The ranking objective gives the best correlation, softmax is next, and the cosine regression is worst by Spearman. A plausible reason, which we did not test, is that the cosine target gives the contradiction and the neutral sentence the same value (0), so it teaches nothing about which non-matches are nearer; softmax and ranking both separate the three kinds. These numbers come from one seed and one small dataset, so read the order as indicative, not as a law; SBERT's own tables show smaller gaps on real data.

### Step 9: one score is not enough

[`src/mini_mteb.py`](src/mini_mteb.py) is a four-task miniature of that benchmark: retrieval (recall@10 among 1,000 paraphrases), STS (Spearman), clustering (k-means with four clusters against the topic, scored by the adjusted Rand index, where 0 is chance and 1 is perfect) and classification (a logistic-regression probe on frozen embeddings predicting the concept of the sentence subject, trained on half the sentences and tested on the other half). We run it on the raw encoder and the three trained models from Step 8.

```python
from contrastive_embed import make_pairs
from mini_mteb import TASKS, rank_by_task, run_mini_mteb

bench_pairs = make_pairs(1000, seed=1)
bench_sents, bench_topics = corpus(800, seed=5)
scores = {name: run_mini_mteb(lambda x, m=m: m(x), vocab, bench_pairs, (sts_a, sts_b, gold), bench_sents, bench_topics)
          for name, m in models.items()}
print(f"{'model':8s}" + "".join(f"{t:>15s}" for t in TASKS))
for name, s in scores.items():
    print(f"{name:8s}" + "".join(f"{s[t]:15.3f}" for t in TASKS))
for task, order in rank_by_task(scores).items():
    print(f"{task:14s} best to worst: {' > '.join(order)}")
```

```text
model         retrieval            sts     clustering classification
raw               0.174          0.693          0.635          0.122
softmax           0.889          0.784         -0.002          0.055
cosine            0.356          0.648          0.014          0.087
mnr               1.000          0.817          0.039          0.335
retrieval      best to worst: mnr > softmax > cosine > raw
sts            best to worst: mnr > softmax > raw > cosine
clustering     best to worst: raw > mnr > cosine > softmax
classification best to worst: mnr > raw > cosine > softmax
```

No model wins everywhere. The ranking objective is best on retrieval, STS and the subject probe; the raw pretrained encoder is by far the best at clustering by topic. The NLI-style objectives use same-topic sentences as negatives, so they teach the encoder to *separate* sentences of one topic, which erodes the coarse topic structure that k-means needs. In a real project that is the argument for choosing the embedding model by the task column that matches your use, not by an average.

## Use it

The triplet loss and the ranking loss exist in PyTorch and sentence-transformers. Check ours against the library where one exists:

```python
from contrastive_embed import triplet_loss, pairwise_contrastive_loss

torch.manual_seed(1)
x, y, z = (torch.nn.functional.normalize(torch.randn(16, 8), dim=-1) for _ in range(3))
ours = triplet_loss(x, y, z, margin=0.5).item()
ref = torch.nn.TripletMarginLoss(margin=0.5, p=2, eps=1e-6)(x, y, z).item()
print(f"triplet: ours {ours:.6f}, torch.nn.TripletMarginLoss {ref:.6f}")

# The ranking loss is torch's cross-entropy on a scaled cosine table; torch's CosineSimilarity builds the table.
cos = torch.nn.CosineSimilarity(dim=-1)
table = cos(x[:, None, :], y[None, :, :]) / 0.05
print("ranking loss:", round(info_nce(x, y, 0.05).item(), 6), round(torch.nn.functional.cross_entropy(table, torch.arange(16)).item(), 6))
```

```text
triplet: ours 0.580080, torch.nn.TripletMarginLoss 0.580080
ranking loss: 12.49117 12.49117
```

For real models you would not write the training loop. With the `sentence-transformers` library (optional, downloads a pretrained encoder, so it does not run in the book) the same setup is below, using the classic `fit` interface; newer versions also offer a `SentenceTransformerTrainer`:

```python
# no-run
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

model = SentenceTransformer("all-MiniLM-L6-v2")                   # a pretrained encoder with mean pooling
pairs = [InputExample(texts=["a hot soup", "a warm broth"]), ...]  # (anchor, positive), or (anchor, positive, hard negative)
loader = DataLoader(pairs, shuffle=True, batch_size=64)           # batch size = number of negatives + 1
loss = losses.MultipleNegativesRankingLoss(model, scale=20.0)     # scale 20 = temperature 0.05
model.fit(train_objectives=[(loader, loss)], epochs=1)
```

Two practical notes from the same ecosystem. The library's ranking loss is built from `(anchor, positive)` or `(anchor, positive, negative)` rows exactly as ours is, so mined hard negatives plug in as the third text. And for evaluation it provides an information-retrieval evaluator that reports recall@k and MRR, as we computed above; the structure (queries, a corpus, a mapping from queries to correct documents) is the one to copy for your own data.

The SBERT objectives are also available as ready-made losses. The calls below download a pretrained model and a dataset, so they do not run in the book:

```python
# no-run
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator

model = SentenceTransformer("bert-base-uncased")                       # raw BERT with mean pooling, the weak baseline
softmax = losses.SoftmaxLoss(model, model.get_sentence_embedding_dimension(), num_labels=3)   # [u; v; |u-v|] classifier
cosine = losses.CosineSimilarityLoss(model)                            # MSE between cos(u, v) and a label in [0, 1]
ranking = losses.MultipleNegativesRankingLoss(model)                   # (anchor, positive, hard negative) triplets
evaluator = EmbeddingSimilarityEvaluator(sts_a, sts_b, gold_scores)    # reports Pearson and Spearman of cosine vs gold
```

For the real benchmark, the `mteb` package runs a model on chosen tasks and writes the per-task scores; it downloads datasets, so it does not run in the book:

```python
# no-run
import mteb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
tasks = mteb.get_tasks(task_types=["Retrieval", "Clustering"], languages=["eng"])   # pick the task types you will use
results = mteb.MTEB(tasks=tasks).run(model, output_folder="mteb_results")          # one score per task and dataset
```

## Common mistakes

- **Duplicate or near-duplicate texts in one batch.** They create false negatives. The loss cannot reach zero and the model is pushed to separate texts that mean the same (step 5). Deduplicate, and when sampling batches avoid putting two pairs from the same source together.
- **Evaluating on pairs from the training distribution with a tiny gallery.** With 20 candidates almost any model reaches recall@10 = 1. Use a gallery that matches production size, and state its size next to the number.
- **Using small batches without compensating.** Few negatives leave the fine distinctions unlearned, as the batch-4 and batch-8 rows show. Increase the batch (gradient caching and large-memory tricks exist) or add hard negatives.
- **Forgetting to normalise.** The loss above assumes unit vectors. With unnormalised outputs the dot-product table can be pushed up by growing the vectors, and the temperature no longer means anything. Normalise inside the model or use cosine similarity.
- **Mining negatives that are really positives.** The closest non-matching text is often an unlabelled correct answer. Check mined negatives against labels or a similarity ceiling before training on them.
- **Mean pooling padding.** Average over real tokens only; padding changes the embedding with batch composition. `SentenceEncoder` uses the mask from [12.3](../03-encoder-models-bert/README.md).

## Summary

- A sentence-embedding model is an encoder (normally pretrained; here trained from scratch on the toy language), pooling (usually the mean) and L2 normalisation, trained on pairs so that cosine similarity reflects meaning.
- Multiple-negatives ranking loss: build the B × B cosine table of anchors against positives, divide by the temperature T, and take row-wise cross-entropy with the diagonal as target. It equals ln B for identical embeddings. Its gradient is (softmax − identity)/(B·T), so the confusable negatives dominate.
- The negatives define the skill learned. Few or easy negatives leave the model coarse (here, batch 4 finds the right topic only 68% of the time and the right sentence 6%); large batches or mined hard negatives give fine distinctions. Hard negatives mainly help when the batch is small, and must be checked for false negatives.
- Evaluate with recall@k and MRR on a gallery of realistic size, using test sentences never seen in training; compare against a trivial baseline such as word overlap.
- Pairwise contrastive and triplet losses use one negative per anchor; the ranking loss gets B − 1 for free.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., Shah, R. (1993). Signature verification using a "Siamese" time delay neural network. *NeurIPS 6*.
- Hadsell, R., Chopra, S., LeCun, Y. (2006). Dimensionality reduction by learning an invariant mapping. *CVPR 2006*. https://doi.org/10.1109/CVPR.2006.100
- Schroff, F., Kalenichenko, D., Philbin, J. (2015). FaceNet: a unified embedding for face recognition and clustering. *CVPR 2015*. https://arxiv.org/abs/1503.03832
- Henderson, M., et al. (2017). Efficient natural language response suggestion for Smart Reply. https://arxiv.org/abs/1705.00652
- van den Oord, A., Li, Y., Vinyals, O. (2018). Representation learning with contrastive predictive coding. https://arxiv.org/abs/1807.03748
- Reimers, N., Gurevych, I. (2019). Sentence-BERT: sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*. https://doi.org/10.18653/v1/D19-1410
- Hofstätter, S., Althammer, S., Schröder, M., Sertkan, M., Hanbury, A. (2020). Improving efficient neural ranking models with cross-architecture knowledge distillation. https://arxiv.org/abs/2010.02666 (MarginMSE)
- Muennighoff, N., Tazi, N., Magne, L., Reimers, N. (2023). MTEB: massive text embedding benchmark. *EACL 2023*. https://arxiv.org/abs/2210.07316
- Karpukhin, V., et al. (2020). Dense passage retrieval for open-domain question answering. *EMNLP 2020*. https://doi.org/10.18653/v1/2020.emnlp-main.550 (in-batch negatives plus BM25 hard negatives)
- Chen, T., Kornblith, S., Norouzi, M., Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML 2020*. https://arxiv.org/abs/2002.05709 (temperature in the normalised loss)
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 10, "Creating text embedding models".
