# 12.22 Embedding models with little or no labelled data

> Track: **Deep** · Time: ~90 min · Prerequisites: [12.5 Training embedding models](../05-training-embedding-models/README.md), [12.3 Encoder models: BERT](../03-encoder-models-bert/README.md)
>
> You will be able to: label unlabelled sentence pairs with a cross-encoder and train a bi-encoder on gold plus silver pairs (Augmented SBERT), train an encoder without labels by denoising auto-encoding (TSDAE) and by dropout contrast (SimCSE), adapt an encoder to a new domain without labels, and say when each helps.

**Origin.** Sentence embedders ([12.5](../05-training-embedding-models/README.md)) are normally trained on labelled pairs, and labels are the scarce part. [Thakur et al. (2021)](#references) proposed Augmented SBERT: a cross-encoder trained on a small gold set labels extra pairs (silver data) for the bi-encoder. [Wang, Reimers and Gurevych (2021)](#references) introduced TSDAE, which trains an encoder from raw sentences by asking a decoder to rebuild them from one vector. [Gao, Yao and Chen (2021)](#references) showed with SimCSE that dropout noise alone provides a useful positive pair; [Carlsson et al. (2021)](#references) (Contrastive Tension) used a similar idea. [Wang et al. (2022)](#references) combined generated queries with cross-encoder labels in GPL for domain adaptation.

## Why this matters

You rarely have a large set of labelled sentence pairs for your own domain: legal clauses, support tickets, product reviews in another language. You usually do have unlabelled text and a handful of labelled examples. This chapter collects the main ways to turn that into a useful embedding model, and measures each on the toy language of [12.3](../03-encoder-models-bert/README.md), where every answer is known ([Alammar and Grootendorst 2024](#references), chapter 10, discuss the same families on real text). One result to keep in mind from the start: each method has a regime where it helps and a regime where it does not, and the toy runs below include both.

## Intuition

A cross-encoder reads two sentences together and is usually a better judge of similarity than a bi-encoder, but it cannot make reusable vectors. So use it as a teacher: let it label many cheap pairs, and let the bi-encoder learn from those labels. That only helps if the teacher is better than the student, a condition we will check rather than assume.

Without any pairs at all, the text itself can supply a training signal. Delete most of the words of a sentence, squeeze what is left through a single vector, and ask a decoder to write the original: to succeed, the vector must keep the sentence's meaning (TSDAE). Or feed the same sentence twice with dropout switched on: the two slightly different encodings are a positive pair and the other sentences in the batch are negatives (SimCSE). And when the text comes from a new domain, you can keep the encoder's masked-language-model training going on that text before any supervised step, so the vocabulary and usage of the domain are not strangers to it.

## The idea, precisely

**Augmented SBERT.** Let G be a small gold set of sentence pairs with similarity labels. (1) Train a cross-encoder on G with binary cross-entropy against labels in [0, 1]. (2) Build candidate pairs from unlabelled sentences: *random recombination* picks two sentences at random (most pairs are unrelated, so the silver set is mostly zeros), and *semantic-search sampling* pairs each sentence with its nearest neighbours under a first-stage embedding model, so that the candidates are informative. (3) Label the candidates with the cross-encoder to get a silver set S. (4) Train the bi-encoder with the cosine-similarity loss ([12.5](../05-training-embedding-models/README.md)) on G together with S. The silver labels are only as good as the cross-encoder.

**TSDAE.** Corrupt a sentence x by deleting a fraction (about 60 percent) of its tokens, giving x̃. The encoder maps x̃ to a single vector z by pooling ([CLS] or the mean). A decoder with cross-attention over only z is trained to output x token by token, with cross-entropy. The decoder is thrown away; z is the sentence embedding. Because z is the only channel between the encoder and the decoder, it must carry the content. The encoder input embeddings and the decoder output layer are tied to share parameters.

**SimCSE.** With dropout active, encode each sentence twice to get two embeddings h and h′; train with the ranking loss of 12.5 where h′ is the positive of h and the other sentences of the batch are negatives. The only difference between the two views is the dropout mask.

**Domain adaptation.** Adaptive pretraining continues an unsupervised objective (masked-language modelling or TSDAE) on target-domain text. A supervised step on labelled data from another domain can follow. The question is how much target-domain retrieval improves with the adaptive step, which we measure.

## Build it

The code is in [`src/low_label_embed.py`](src/low_label_embed.py).

### Step 1: a shared starting point and the evaluation sets

We pretrain the 12.3 encoder with masked-language modelling and evaluate any sentence embedder on two things: STS (Spearman correlation between cosines and a graded gold score, from [12.5](../05-training-embedding-models/README.md)) and paraphrase retrieval (recall@10 among 500 candidates). The raw mean-pooled encoder is the baseline.

```python
import copy
import torch
from scipy.stats import spearmanr
from low_label_embed import (BertConfig, CrossEncoder, MaskedLM, TSDAE, WordVocab, neighbour_pairs, pair_ids,
                             random_pairs, train_bi_encoder_cosine, train_cross_encoder, train_mlm, train_simcse,
                             train_tsdae)
from contrastive_embed import SentenceEncoder, embed, encode_all, make_pairs, recall_at_k
from sbert_objectives import concept_jaccard, encode_words, make_sts, sts_scores
from toy_topics import corpus

torch.set_num_threads(1)
vocab = WordVocab()
cfg = BertConfig(vocab_size=len(vocab), max_len=24, d_model=64, n_heads=4, n_layers=2, dropout=0.1)
pre_sents, _ = corpus(4000, seed=0)
torch.manual_seed(0)
mlm = MaskedLM(cfg)
train_mlm(mlm, torch.tensor([vocab.encode(s, 12) for s in pre_sents]), vocab.mask, [0, 1, 2, 3, 4], steps=800, batch=64, lr=2e-3)
pretrained = mlm.encoder

test_a, test_b, test_gold = make_sts(600, seed=1)
test_ai, test_bi = encode_words(test_a, vocab), encode_words(test_b, vocab)
ret_a, ret_b, _ = encode_all(make_pairs(500, seed=1), vocab)


def evaluate(model):
    model.eval()
    r = recall_at_k(embed(model, ret_a), embed(model, ret_b))
    return sts_scores(lambda x: model(x), test_ai, test_bi, test_gold)["spearman"], r[10]


def fresh():
    return SentenceEncoder(copy.deepcopy(pretrained))


sts, rec = evaluate(fresh())
print(f"raw encoder: STS Spearman {sts:.3f}, paraphrase recall@10 {rec:.3f} (chance 0.020)")
```

```text
raw encoder: STS Spearman 0.584, paraphrase recall@10 0.178 (chance 0.020)
```

The raw encoder knows which words go together but was never asked to make cosine mean similarity: its paraphrase retrieval is weak. Every method below is judged against these two numbers.

### Step 2: Augmented SBERT

The gold set has 100 graded pairs; the unlabelled pool is 600 sentences. We compare a bi-encoder trained on the gold pairs alone, gold plus silver pairs from random recombination, gold plus silver from semantic search with the raw encoder (three neighbours per sentence), gold plus an *oracle* silver set (labelled with the true graded score, which stands in for a perfect teacher), and 600 gold pairs.

```python
gold_a, gold_b, gold_y = make_sts(100, seed=10)
gold_y = torch.tensor(gold_y, dtype=torch.float32)
pool, _ = corpus(600, seed=7)
pool_ids = encode_words(pool, vocab)

ce = CrossEncoder(copy.deepcopy(pretrained))
train_cross_encoder(ce, pair_ids(gold_a, gold_b, vocab), gold_y, steps=400, lr=1e-3)
ce_rho = spearmanr(ce.score(pair_ids(test_a, test_b, vocab)).numpy(), test_gold)[0]
print(f"cross-encoder trained on 100 gold pairs: STS Spearman {ce_rho:.3f}")


def with_silver(pairs, labeller):
    a, b = [pool[i] for i, _ in pairs], [pool[j] for _, j in pairs]
    y = labeller(a, b)
    return a, b, torch.as_tensor(y, dtype=torch.float32)


ce_label = lambda a, b: ce.score(pair_ids(a, b, vocab))
oracle_label = lambda a, b: [concept_jaccard(x, y) for x, y in zip(a, b)]
with torch.no_grad():
    pool_emb = fresh().eval()(pool_ids)
rand_pairs, knn_pairs = random_pairs(len(pool), 600, seed=0), neighbour_pairs(pool_emb, 3)


def train_on(extra=None, steps=200):
    a, b, y = encode_words(gold_a, vocab), encode_words(gold_b, vocab), gold_y
    if extra is not None:
        a, b, y = (torch.cat([a, encode_words(extra[0], vocab)]), torch.cat([b, encode_words(extra[1], vocab)]),
                   torch.cat([y, extra[2]]))
    m = fresh()
    train_bi_encoder_cosine(m, a, b, y, steps=steps)
    return evaluate(m)


full_a, full_b, full_y = make_sts(600, seed=11)
m_full = fresh()
train_bi_encoder_cosine(m_full, encode_words(full_a, vocab), encode_words(full_b, vocab), torch.tensor(full_y, dtype=torch.float32), steps=200)
runs = {
    "gold 100 only": train_on(),
    "gold + silver (random pairs, cross-encoder labels)": train_on(with_silver(rand_pairs, ce_label)),
    "gold + silver (semantic search, cross-encoder labels)": train_on(with_silver(knn_pairs, ce_label)),
    "gold + silver (semantic search, oracle labels)": train_on(with_silver(knn_pairs, oracle_label)),
    "gold 600 (all labelled)": evaluate(m_full),
}
for name, (s, r) in runs.items():
    print(f"{name:55s} STS {s:.3f}  recall@10 {r:.3f}")
```

```text
cross-encoder trained on 100 gold pairs: STS Spearman 0.345
gold 100 only                                           STS 0.523  recall@10 0.230
gold + silver (random pairs, cross-encoder labels)      STS 0.612  recall@10 0.180
gold + silver (semantic search, cross-encoder labels)   STS 0.569  recall@10 0.318
gold + silver (semantic search, oracle labels)          STS 0.616  recall@10 0.416
gold 600 (all labelled)                                 STS 0.694  recall@10 0.458
```

Read the table in three parts. First, the cross-encoder trained on 100 pairs is a poor teacher (Spearman 0.345, well below the 0.58 of the untrained bi-encoder), because judging a pair needs it to align words across the two sentences and 100 pairs are too few to learn that. Second, its silver labels still help the STS score of the bi-encoder (0.523 gold-only to 0.569 and 0.612), but not reliably: with random pairs the retrieval score drops (0.230 to 0.180), because the random pairs are almost all unrelated and teach "far apart", and with semantic-search pairs it rises (0.318). Third, silver labels from a perfect teacher (the oracle row) reach STS 0.616 and recall@10 0.416, still short of 600 gold pairs (0.694 and 0.458). The lesson matches the method's premise: a silver set is worth what its labeller is worth, and sampling matters, since semantic-search pairs are informative and random ones are mostly easy. These are single-seed runs on a small set, so differences of a few hundredths are not evidence.

### Step 3: TSDAE

`delete_tokens` removes about 60 percent of the ordinary tokens of each row (never [CLS], [SEP] or padding, and never all of them). The decoder is one Transformer decoder layer whose memory is the single sentence vector, shape (batch, 1, d). We train on 2,000 unlabelled sentences for 400 steps and compare [CLS] pooling with mean pooling.

```python
from low_label_embed import delete_tokens

unlabelled = encode_words(corpus(2000, seed=3)[0], vocab)
g = torch.Generator().manual_seed(0)
print("one row, original :", " ".join(vocab.decode(unlabelled[0])).replace(" [PAD]", ""))
print("one row, corrupted:", " ".join(vocab.decode(delete_tokens(unlabelled[:1], 0.6, g)[0])).replace(" [PAD]", ""))

tsdae_results = {}
for pooling in ["mean", "cls"]:
    torch.manual_seed(0)
    model = TSDAE(copy.deepcopy(pretrained), pooling)
    losses = train_tsdae(model, unlabelled, steps=400)
    tsdae_results[pooling] = evaluate(SentenceEncoder(model.encoder))
    s, r = tsdae_results[pooling]
    print(f"TSDAE {pooling:4s} pooling: loss {losses[0]:.2f} -> {losses[-1]:.2f}   STS {s:.3f}   recall@10 {r:.3f}")
```

```text
one row, original : [CLS] the stadium and the game wins [SEP]
one row, corrupted: [CLS] the game [SEP]
TSDAE mean pooling: loss 4.85 -> 1.54   STS 0.755   recall@10 0.396
TSDAE cls  pooling: loss 4.87 -> 1.54   STS 0.723   recall@10 0.490
```

With no labels at all, 400 steps of TSDAE lift the STS score from 0.584 to 0.755 (mean pooling) and paraphrase recall@10 from 0.178 to 0.40 to 0.49, which beats every Step 2 run that used 100 gold pairs and the trained cross-encoder as teacher. The decoder loss falls from 4.85 to 1.54, not to zero: after 60 percent deletion the original is not recoverable from the survivors, and 1.5 nats is the price of that ambiguity. The two poolings reach almost the same reconstruction loss but differ on the downstream metrics, and which is better depends on the metric (mean pooling on STS, [CLS] on retrieval here), so choose by your own task. Both beat the raw encoder, so the denoising task alone teaches the encoder something about whole-sentence meaning, because it has to compress a sentence into one vector to pass the decoder.

### Step 4: SimCSE

The model is the ordinary sentence encoder with dropout 0.1 in the encoder layers. We train 150 steps on the same unlabelled sentences at two temperatures.

```python
simcse_results = {}
for T in [0.05, 0.5]:
    torch.manual_seed(0)
    model = fresh()
    losses = train_simcse(model, unlabelled, steps=150, temperature=T)
    simcse_results[T] = evaluate(model)
    s, r = simcse_results[T]
    print(f"SimCSE T={T}: loss {losses[0]:.2f} -> {losses[-1]:.2f}   STS {s:.3f}   recall@10 {r:.3f}")
```

```text
SimCSE T=0.05: loss 2.96 -> 0.32   STS 0.482   recall@10 0.218
SimCSE T=0.5: loss 3.86 -> 2.71   STS 0.674   recall@10 0.342
```

SimCSE at the usual temperature of 0.05 *hurts* STS (0.482, below the raw 0.584), while a gentler temperature of 0.5 helps (0.674). The reason for the first is visible in the loss: it drops to 0.32 because telling a sentence from its own dropout twin among 63 others is easy, and the model solves it by making every sentence distinct, spreading distinct sentences apart including paraphrases. The positive pair here is the identical sentence, so SimCSE cannot, by construction, learn that a paraphrase should be near; it can only fix the shape of the embedding space (spreading it out so cosine is informative). That is the reason SimCSE-style training is a strong cheap baseline on real text, where the encoder starts from a space with narrow cones of vectors, and a weaker one than a true paraphrase signal. In this toy, TSDAE, whose decoder has to reconstruct words, is clearly the better label-free objective.

### Step 5: domain adaptation

Now the domain moves. We pretrain a fresh encoder on three topics (food, sport, weather) only; music is the target domain, so its words were never seen in pretraining. We have 300 labelled paraphrase pairs from the source topics and unlabelled music sentences. Target-domain recall@10 is measured among 300 music sentences' paraphrases.

```python
from contrastive_embed import train_contrastive

cfg0 = BertConfig(vocab_size=len(vocab), max_len=24, d_model=64, n_heads=4, n_layers=2, dropout=0.0)
all_sents, all_topics = corpus(6000, seed=0)
source = [s for s, t in zip(all_sents, all_topics) if t != 3]
target = [s for s, t in zip(all_sents, all_topics) if t == 3]
to_ids = lambda xs: torch.tensor([vocab.encode(s, 12) for s in xs])
torch.manual_seed(0)
src_mlm = MaskedLM(cfg0)
train_mlm(src_mlm, to_ids(source[:4000]), vocab.mask, [0, 1, 2, 3, 4], steps=600, batch=64, lr=2e-3)
src_enc = src_mlm.encoder

src_pairs = [p for p in make_pairs(3000, seed=0) if p[2] != 3][:800]
tgt_pairs = [p for p in make_pairs(1500, seed=1) if p[2] == 3][:300]
sa, sb, _ = encode_all(src_pairs, vocab)
ta, tb, _ = encode_all(tgt_pairs, vocab)
target_ids = to_ids(target[:800])


def target_recall(encoder, supervised_steps=0):
    m = SentenceEncoder(copy.deepcopy(encoder))
    if supervised_steps:
        train_contrastive(m, sa, sb, steps=supervised_steps, batch=64, temperature=0.05)
    m.eval()
    return recall_at_k(embed(m, ta), embed(m, tb))[10]


torch.manual_seed(0)
tsdae_t = TSDAE(copy.deepcopy(src_enc), "mean")
train_tsdae(tsdae_t, target_ids, steps=400)
adapted = tsdae_t.encoder
rows = {
    "source-pretrained encoder, no labels": target_recall(src_enc),
    "+ supervised pairs from the source topics": target_recall(src_enc, 150),
    "+ TSDAE on unlabelled target text (no labels)": target_recall(adapted),
    "+ TSDAE on target, then supervised source pairs": target_recall(adapted, 150),
}
for name, r in rows.items():
    print(f"{name:52s} target recall@10 {r:.3f}   (chance 0.033)")
```

```text
source-pretrained encoder, no labels                 target recall@10 0.073   (chance 0.033)
+ supervised pairs from the source topics            target recall@10 0.320   (chance 0.033)
+ TSDAE on unlabelled target text (no labels)        target recall@10 0.190   (chance 0.033)
+ TSDAE on target, then supervised source pairs      target recall@10 0.563   (chance 0.033)
```

Without any adaptation the encoder has never seen the target words (recall@10 0.073, barely above chance). Supervised pairs from the *source* topics lift it to 0.320, because the skill of pairing a sentence with its paraphrase partly transfers. TSDAE on 800 unlabelled target sentences alone reaches 0.190 with no labels, and adaptation followed by the same supervised step reaches 0.563, well above either part. The adaptive step puts the new domain's words and their usage into the encoder, and the supervised step teaches the task; neither replaces the other. Again one seed and a small gallery, so read the order, not the third digit.

## Use it

The pieces exist in `sentence-transformers`. The calls download models and datasets, so they do not run in the book:

```python
# no-run
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers.datasets import DenoisingAutoEncoderDataset
from torch.utils.data import DataLoader

# Augmented SBERT: train a cross-encoder on gold pairs, then score unlabelled pairs to make silver data.
cross = CrossEncoder("distilroberta-base", num_labels=1)
cross.fit(train_dataloader=gold_loader, epochs=1)
silver_scores = cross.predict(candidate_pairs)                      # then train the bi-encoder with CosineSimilarityLoss

# TSDAE: delete 60% of the words, rebuild the sentence from the pooled vector (CLS pooling in the paper).
bi = SentenceTransformer("bert-base-uncased")
data = DenoisingAutoEncoderDataset(unlabelled_sentences)            # adds deletion noise
loader = DataLoader(data, batch_size=8, shuffle=True)
loss = losses.DenoisingAutoEncoderLoss(bi, decoder_name_or_path="bert-base-uncased", tie_encoder_decoder=True)
bi.fit(train_objectives=[(loader, loss)], epochs=1)

# SimCSE: the same sentence twice, dropout does the rest.
pairs = [InputExample(texts=[s, s]) for s in unlabelled_sentences]
simcse = losses.MultipleNegativesRankingLoss(bi)
```

Our `CrossEncoder`, `TSDAE` and `train_simcse` are the same mechanisms in a few lines each. Two related methods are worth knowing by name. *Contrastive Tension* trains the same encoder against a copy of itself on identical and different sentences. *GPL* (generative pseudo labelling) uses a generator to write queries for target-domain passages and a cross-encoder to label the (query, passage) pairs, then trains the retriever with the margin objective of [12.5](../05-training-embedding-models/README.md); it is Augmented SBERT with the pairs themselves generated.

## Common mistakes

- **Trusting the teacher.** Silver labels are as good as the cross-encoder. Check the cross-encoder on a held-out gold sample before labelling thousands of pairs; a weak one adds noise (Step 2).
- **Random pairs only.** Most random pairs are unrelated, so the silver set is almost all zeros and teaches little about the near cases that matter. Use semantic-search sampling, or a mix.
- **Judging an unsupervised method on one metric.** TSDAE and SimCSE move STS and retrieval differently; measure the task you care about on held-out data from your domain.
- **SimCSE with dropout off.** The two views are then identical and the loss collapses to a constant; keep dropout above zero in training mode (our function asserts it).
- **Adapting, then forgetting.** Continuing unsupervised training on target text for too long can erase the general skill. Hold out a source-domain check and stop early.
- **Reading a single seed as a ranking.** Every table here is one seed. Repeat with several seeds before you choose a method.

## Summary

- Labelled sentence pairs are scarce; unlabelled text and a small gold set are common. Augmented SBERT, TSDAE, SimCSE and adaptive pretraining each turn that into a better embedder.
- Augmented SBERT: train a cross-encoder on gold, label sampled pairs (silver), train the bi-encoder on both. It works only as well as the teacher and the sampling; here a 100-pair teacher was weak and gave mixed gains, while an oracle teacher approached full supervision.
- TSDAE deletes about 60 percent of the tokens, pools the corrupted sentence into one vector and reconstructs the original through a decoder that sees only that vector. In the toy it gave the best label-free STS and retrieval.
- SimCSE uses dropout noise to make a positive pair. It reshapes the space but cannot learn paraphrase from identical positives; at temperature 0.05 it hurt STS here.
- Domain adaptation: unsupervised training on target text followed by supervised training lifted target recall@10 from 0.32 (supervised only) to 0.56.
- Always measure on held-out data from the target domain, and treat single-seed differences with caution.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Thakur, N., Reimers, N., Daxenberger, J., Gurevych, I. (2021). Augmented SBERT: data augmentation method for improving bi-encoders for pairwise sentence scoring tasks. *NAACL 2021*. https://arxiv.org/abs/2010.08240
- Wang, K., Reimers, N., Gurevych, I. (2021). TSDAE: using transformer-based sequential denoising auto-encoder for unsupervised sentence embedding learning. *Findings of EMNLP 2021*. https://arxiv.org/abs/2104.06979
- Gao, T., Yao, X., Chen, D. (2021). SimCSE: simple contrastive learning of sentence embeddings. *EMNLP 2021*. https://arxiv.org/abs/2104.08821
- Carlsson, F., Gogoulou, E., Ylipaa, E., Cuba Gyllensten, A., Sahlgren, M. (2021). Semantic re-tuning with contrastive tension. *ICLR 2021*.
- Wang, K., Thakur, N., Reimers, N., Gurevych, I. (2022). GPL: generative pseudo labeling for unsupervised domain adaptation of dense retrieval. *NAACL 2022*. https://arxiv.org/abs/2112.07577
- Gururangan, S., et al. (2020). Don't stop pretraining: adapt language models to domains and tasks. *ACL 2020*. https://arxiv.org/abs/2004.10964
- Reimers, N., Gurevych, I. (2019). Sentence-BERT: sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*. https://doi.org/10.18653/v1/D19-1410
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 10, "Creating text embedding models".
