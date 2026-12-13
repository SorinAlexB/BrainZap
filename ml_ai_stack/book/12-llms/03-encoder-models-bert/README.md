# 12.3 Encoder models: BERT

> Track: **Core** · Time: ~75 min · Prerequisites: [9.4 Attention](../../09-architectures/04-attention/README.md) and [9.5 The Transformer from scratch](../../09-architectures/05-transformer-from-scratch/README.md) (the Transformer block), [12.2 Tokenization](../02-tokenization/README.md), [9.6 Embeddings and representation learning](../../09-architectures/06-embeddings-and-representation-learning/README.md)
>
> You will be able to: explain how an encoder differs from a decoder, implement BERT's masked-language-model objective with its 80/10/10 rule, pretrain a tiny encoder, and read what it learned from its predictions and embeddings.

**Origin.** BERT (Bidirectional Encoder Representations from Transformers) was introduced by Devlin, Chang, Lee and Toutanova at Google ([Devlin et al. 2019](#references)). It pretrained a Transformer encoder on two tasks, masked-word prediction and next-sentence prediction, then fine-tuned it, and it set new results on eleven language-understanding benchmarks. RoBERTa later showed that dropping next-sentence prediction and training longer on more data works better ([Liu et al. 2019](#references)).

> This chapter reuses the Transformer block. The blocks are the ones from [9.5](../../09-architectures/05-transformer-from-scratch/README.md) with the causal mask removed, so if attention and the block are new to you, read 9.4 and 9.5 first.

## Why this matters

Not every language task is generation. Classifying support tickets, tagging names in a document, finding the passage that answers a question, or deduplicating near-identical records all need a good *representation* of a whole text, built from both left and right context. Encoder models like BERT do this with a fraction of the compute of a generative LLM, and they still power most production classification and retrieval systems ([Alammar and Grootendorst 2024](#references), chapters 4 and 8). The embedding models of [12.5](../05-training-embedding-models/README.md) and the retrieval systems of Part 13 are built on them.

## Intuition

A GPT reads left to right: when it builds the vector for "bank" in "the bank of the river", it cannot see "river". That is necessary for generation, because the future does not exist yet, but it is a handicap for understanding. An encoder removes the causal mask, so every token attends to every other token in both directions.

That breaks the GPT training objective: if every position can see every other, "predict the next token" is trivial (just look at it). BERT's fix is a fill-in-the-blank game. Hide 15% of the tokens and ask the model to recover them from the rest:

```text
input : the hot [MASK] boils near the pan today
target:          soup
```

To win, the model must learn which words fit which contexts: what is hot, what boils, what goes with "pan". That is a lot of what "understanding" a word means, and it is learned from raw text with no labels.

## The idea, precisely

**Architecture.** The same Transformer blocks as in 9.5, with two differences: no causal mask, and a **padding mask** so that [PAD] tokens added to make a batch rectangular are never attended to (their keys get score −∞). The original BERT also normalises after each residual addition ("post-norm"); we use pre-norm, as in 9.5, because it trains more stably at small scale. BERT-base has 12 layers, d = 768, 12 heads and about 110 million parameters; BERT-large has 24 layers, d = 1024, 16 heads and about 340 million, with a 30,000-token WordPiece vocabulary and inputs of up to 512 tokens.

**Input format.** `[CLS] tokens [SEP]` for one segment, `[CLS] A [SEP] B [SEP]` for a pair, with a learned segment embedding added to tell A from B. The output vector at `[CLS]` is meant to summarise the input for classification ([12.4](../04-fine-tuning-encoders/README.md)).

**Masked language model (MLM).** Choose 15% of the non-special positions as targets. Of the chosen positions:

- 80% are replaced by `[MASK]`,
- 10% are replaced by a random token,
- 10% are left unchanged.

The loss is the cross-entropy of the model's prediction at the chosen positions only:

```text
L_MLM = −(1/|M|) Σ_{i ∈ M} log P(x_i | corrupted input)
```

where M is the set of chosen positions. Why not always use [MASK]? Because [MASK] never appears when the model is later used on real text. If every target were a [MASK], the model could learn to produce good vectors only at [MASK] positions. With 10% random and 10% unchanged, any position might be a target, so the model must keep a useful representation of every token, including ones it can see.

**The MLM head.** A dense layer, GELU and LayerNorm, then logits computed with the transposed token-embedding matrix (tied weights: the output matrix is the embedding matrix reused) plus a bias.

**Next-sentence prediction (NSP).** BERT's second task: given segments A and B, predict from [CLS] whether B followed A in the corpus or was drawn at random. RoBERTa found that removing it does not hurt and sometimes helps, so we skip it.

**Cost of the objective.** Only 15% of positions produce a loss, where a GPT gets a loss at every position. Encoders learn less per token processed; they are trained because the bidirectional representations are worth it.

### The encoder family

BERT's recipe has been changed in four main directions.

**ALBERT: fewer parameters, same depth** ([Lan et al. 2020](#references)). Two changes. *Factorised embeddings*: the token embedding table has V rows, and V is large, so instead of a V × H table (H the hidden width) use V × E with a small E and a linear map E × H up to the hidden size; the table cost V·H falls to V·E + E·H. *Cross-layer parameter sharing*: all L layers use the **same** block, so the block's parameters count once, not L times. For width H a block of this chapter has 12H² + 13H parameters (attention 4H² + 4H, feed-forward 8H² + 5H, two LayerNorms 4H), and the encoder has

```text
BERT:    (V + P)·H                     +  L · (12H² + 13H)  +  2H
ALBERT:  (V + P)·E + E·H + H           +  1 · (12H² + 13H)  +  2H        (P = number of positions; 1 block if shared)
```

Sharing saves parameters, not computation: the forward pass still runs L layers.

**ELECTRA: learn from every token** ([Clark et al. 2020](#references)). MLM learns only from the 15% of positions it masks. ELECTRA trains two networks: a small *generator*, an MLM; and a *discriminator*, the model to keep. The generator fills the masked positions with tokens **sampled** from its predictions; the discriminator gets the repaired text and labels *every* token as original (0) or replaced (1). The labels are r_i = 1 exactly where the sampled token differs from the original (if the generator happens to sample the right word, that position counts as original), and the discriminator's loss is a binary cross-entropy averaged over all real tokens. The two losses are added, L = L_MLM(generator) + λ · L_disc, with λ = 50 in the paper because the binary loss is small. This is not a GAN: the generator is trained with plain MLM, not to fool the discriminator, since sampling is not differentiable.

**DeBERTa: content and position kept apart** ([He et al. 2021](#references)). BERT adds the position embedding to the token embedding at the input, mixing the two forever. DeBERTa keeps a content vector H_i per token and a separate *relative position* vector P_{δ(i,j)}, with δ(i, j) the clipped distance i − j, and writes the attention score as the sum of three terms,

```text
A_ij = Qc_i · Kc_j        (content to content)
     + Qc_i · Kr_δ(i,j)   (content to position: what position relative to me matters, given what I am)
     + Kc_j · Qr_δ(j,i)   (position to content: what is at this relative position, given what it is)
```

with Qc = Hc·W_q,c, Kc = Hc·W_k,c and the position projections Kr = P·W_k,r and Qr = P·W_q,r, divided by √(3d) because there are three terms. There are no absolute position vectors in the attention (DeBERTa adds absolute positions only near the output, for the decoding of masked tokens).

**ModernBERT** (2024) keeps the encoder idea and brings in what has been learned from decoders since 2019: rotary position embeddings, GeGLU feed-forward layers, no biases, alternating local (sliding-window) and global attention for speed on long inputs, unpadded batches, and a context of 8,192 tokens, trained on roughly two trillion tokens. It is a better-engineered BERT, not a new objective.

**Encoder-decoder pretraining: T5 and BART.** T5 ([Raffel et al. 2020](#references)) casts every task as text in, text out and pretrains with **span corruption**: pick random spans of the input (about 15% of the tokens, mean length 3), replace each span by one sentinel token <s0>, <s1>, ..., and train the decoder to output the sentinels each followed by the tokens it hides, then an end token:

```text
original :  the tune tapes near the quiet album
input    :  the tune <s0> the quiet album
target   :  <s0> tapes near <eos>
```

Inserting the target spans back into the input at their sentinels restores the text. The encoder reads the corrupted text bidirectionally; the decoder generates only the missing pieces, so the target is short and the cost per sequence is low. BART ([Lewis et al. 2020](#references)) corrupts differently and has the decoder regenerate the *whole* original: it tries token masking, token deletion, text infilling (a span, of random length including zero, replaced by one [MASK]), sentence permutation and document rotation, and found text infilling plus sentence shuffling to work best.

## Build it

We need text where we can check what the model learned, so we use a small synthetic language defined in [`src/toy_topics.py`](src/toy_topics.py): sentences about four topics (food, sport, weather, music) built from 104 content words, plus a few function and filler words. Every content word belongs to one topic and one part of speech, and has one synonym. The encoder is in [`src/bert_mini.py`](src/bert_mini.py); the family of Steps 7 to 10 is in [`src/encoder_family.py`](src/encoder_family.py) and [`src/span_corruption.py`](src/span_corruption.py). The same language is used in chapters 12.4 to 12.6.

### Step 1: the corpus and vocabulary

```python
import math
import torch
torch.set_num_threads(1)   # one thread keeps the trained numbers identical across machines
from toy_topics import corpus, WordVocab, TOPIC_NAMES, WORD_TOPIC, CONTENT_WORDS, TOPICS, SYNONYM
from bert_mini import BertConfig, MaskedLM, mask_tokens, train_mlm

vocab = WordVocab()
train_sents, train_topics = corpus(4000, seed=0)
val_sents, val_topics = corpus(500, seed=1)
for s, t in zip(train_sents[:4], train_topics[:4]):
    print(f"{TOPIC_NAMES[t]:>8}: {' '.join(s)}")
print("vocabulary:", len(vocab), "ids, of which 5 special:", vocab.itos[:5])

MAX_LEN = 12
train_ids = torch.tensor([vocab.encode(s, MAX_LEN) for s in train_sents])
val_ids = torch.tensor([vocab.encode(s, MAX_LEN) for s in val_sents])
print(train_ids[0].tolist())
```

```text
   music: the tune tapes near the quiet album
 weather: the chilly sky freezes the forecast
 weather: the sky chills near the dark heavens here
 weather: the dark tempest drops the wind
vocabulary: 119 ids, of which 5 special: ['[PAD]', '[CLS]', '[SEP]', '[MASK]', '[UNK]']
[1, 103, 111, 99, 62, 103, 79, 6, 2, 0, 0, 0]
```

Every sequence is `[CLS]` (id 1), the words, `[SEP]` (id 2), then `[PAD]` (id 0) up to 12 positions. No labels are used for pretraining; the topic ids are kept only to evaluate later.

### Step 2: masking

```python
SPECIAL = [vocab.pad, vocab.cls, vocab.sep, vocab.mask, vocab.unk]
g = torch.Generator().manual_seed(0)
corrupted, labels = mask_tokens(train_ids, vocab.mask, len(vocab), SPECIAL, g)
for i in range(2):
    print("original :", " ".join(vocab.decode(train_ids[i])).replace(" [PAD]", ""))
    print("corrupted:", " ".join(vocab.decode(corrupted[i])).replace(" [PAD]", ""))
    print("targets  :", [vocab.itos[t] for t in labels[i] if t != -100])

chosen = labels != -100
real = train_ids != vocab.pad
n_real = int((real & (train_ids != vocab.cls) & (train_ids != vocab.sep)).sum())
print(f"chosen {int(chosen.sum())} of {n_real} word positions = {chosen.sum().item() / n_real:.3f}")
print(f"of the chosen: [MASK] {(corrupted[chosen] == vocab.mask).float().mean():.3f}, "
      f"unchanged {(corrupted[chosen] == train_ids[chosen]).float().mean():.3f}")
```

```text
original : [CLS] the tune tapes near the quiet album [SEP]
corrupted: [CLS] the [MASK] [MASK] near the quiet album [SEP]
targets  : ['tune', 'tapes']
original : [CLS] the chilly sky freezes the forecast [SEP]
corrupted: [CLS] the chilly sky freezes the forecast [SEP]
targets  : []
chosen 4052 of 27280 word positions = 0.149
of the chosen: [MASK] 0.811, unchanged 0.093
```

About 15% of word positions are targets (the second sentence happens to get none); about 80% of those become [MASK]. The expected "unchanged" share is 0.1 + 0.1/114 ≈ 0.101, slightly above 10% because a random replacement is drawn from all 114 ordinary ids and sometimes draws the original word. With 4,052 targets the standard error of that share is about 0.005, so 0.093 is ordinary sampling noise.

### Step 3: a tiny encoder and its starting loss

```python
torch.manual_seed(0)
cfg = BertConfig(vocab_size=len(vocab), max_len=MAX_LEN, d_model=64, n_heads=4, n_layers=2)
mlm = MaskedLM(cfg)
print(f"parameters: {sum(p.numel() for p in mlm.parameters()):,}")

# A strong baseline that ignores context: predict every target with the corpus word frequencies.
counts = torch.bincount(train_ids[train_ids > 4], minlength=len(vocab)).float()
freq = counts / counts.sum()
targets = train_ids[(train_ids > 4)]
unigram_loss = -(freq[targets].log()).mean().item()
print(f"ln V = {math.log(len(vocab)):.2f}, context-free (unigram) loss = {unigram_loss:.2f}")
```

```text
parameters: 112,887
ln V = 4.78, context-free (unigram) loss = 3.82
```

An untrained model sits near ln V. A model that has learned only word frequencies, and nothing about context, would reach the unigram loss. Anything below that comes from using the context.

### Step 4: pretrain

```python
losses = train_mlm(mlm, train_ids, vocab.mask, SPECIAL, steps=1500, batch=64, lr=2e-3)
print(f"MLM loss: first 50 steps {sum(losses[:50]) / 50:.2f}, last 100 steps {sum(losses[-100:]) / 100:.2f}")
```

```text
MLM loss: first 50 steps 3.60, last 100 steps 1.47
```

The loss ends far below the unigram baseline, so the model uses context. (Numbers in this chapter's training steps can differ slightly in the last digit on other machines.)

### Step 5: what did it learn?

First, fill in blanks in sentences it has never seen.

```python
@torch.no_grad()
def fill_mask(words, k=5):
    ids = torch.tensor([vocab.encode(words, MAX_LEN)])
    pos = words.index("[MASK]") + 1  # +1 for [CLS]
    mlm.eval()
    probs = mlm(ids)[0, pos].softmax(-1)
    top = probs.topk(k)
    return [(vocab.itos[i], round(p, 2)) for p, i in zip(top.values.tolist(), top.indices.tolist())]

for s in ["the hot [MASK] boils the pan", "the fast [MASK] kicks the game today", "the singer [MASK] near the catchy tune"]:
    print(f"{s:38s} -> {fill_mask(s.split())}")
```

```text
the hot [MASK] boils the pan           -> [('pastry', 0.16), ('meal', 0.12), ('soup', 0.1), ('cake', 0.09), ('pan', 0.09)]
the fast [MASK] kicks the game today   -> [('squad', 0.12), ('coach', 0.11), ('player', 0.1), ('game', 0.1), ('athlete', 0.08)]
the singer [MASK] near the catchy tune -> [('plays', 0.3), ('chants', 0.15), ('composes', 0.12), ('records', 0.11), ('sings', 0.1)]
```

Every prediction is a word of the right topic and the right part of speech: food nouns after "the hot", sport nouns before "kicks", music verbs between "singer" and "near". The probabilities are spread over several candidates because the language really does allow all of them. Now measure that on the 500 validation sentences: mask one content word per sentence and check whether the top prediction has the same topic.

```python
@torch.no_grad()
def masked_topic_accuracy(model, sents):
    model.eval()
    same_topic = exact = 0
    for s in sents:
        i = next(j for j, w in enumerate(s) if w in WORD_TOPIC)          # first content word
        masked = s[:i] + ["[MASK]"] + s[i + 1:]
        logits = model(torch.tensor([vocab.encode(masked, MAX_LEN)]))[0, i + 1]
        logits[:5] = float("-inf")                                       # never predict a special token
        pred = vocab.itos[logits.argmax()]
        same_topic += WORD_TOPIC.get(pred) == WORD_TOPIC[s[i]]
        exact += pred == s[i]
    return same_topic / len(sents), exact / len(sents)

topic_acc, exact_acc = masked_topic_accuracy(mlm, val_sents)
print(f"top prediction has the right topic: {topic_acc:.3f} (chance 0.25); exact word: {exact_acc:.3f}")
```

```text
top prediction has the right topic: 1.000 (chance 0.25); exact word: 0.112
```

The topic is almost always right, but the exact word much less often. That is not a failure: in this language every adjective of a topic fits every sentence of that topic equally well, so from the context alone the best possible exact accuracy is low. MLM learns what *could* go in a slot, which is exactly the kind of knowledge that transfers.

Second, the input embeddings. Words used in the same contexts should get similar vectors: the **distributional hypothesis** ([Harris 1954](#references)).

```python
E = torch.nn.functional.normalize(mlm.encoder.tok.weight.detach(), dim=1)
sims = (E @ E.T).fill_diagonal_(-1)        # a word is not its own neighbour
for w in ["soup", "wind", "song", "fast"]:
    i = vocab.stoi[w]
    nearest = [vocab.itos[j] for j in sims[i].topk(4).indices]
    print(f"{w:>6}: {nearest}")

POS = {w: pos for parts in TOPICS.values() for pos, pairs in parts.items() for pair in pairs for w in pair}
nn_of = {w: vocab.itos[int(sims[vocab.stoi[w]].argmax())] for w in CONTENT_WORDS}
same = sum(WORD_TOPIC.get(nn_of[w]) == WORD_TOPIC[w] and POS.get(nn_of[w]) == POS[w] for w in CONTENT_WORDS)
print(f"nearest neighbour has the same topic and part of speech for {same} of {len(CONTENT_WORDS)} content words")
syn = sum(nn_of[w] == SYNONYM[w] for w in CONTENT_WORDS)
print(f"nearest neighbour is the synonym for {syn} of {len(CONTENT_WORDS)}")
```

```text
  soup: ['loaf', 'dinner', 'broth', 'cook']
  wind: ['rain', 'sky', 'mist', 'tempest']
  song: ['group', 'record', 'piano', 'vocalist']
  fast: ['skilled', 'quick', 'talented', 'powerful']
nearest neighbour has the same topic and part of speech for 104 of 104 content words
nearest neighbour is the synonym for 17 of 104
```

Nobody told the model about topics or parts of speech. It discovered both from co-occurrence alone. Note what it did *not* learn: the nearest neighbour is the synonym for only 17 of 104 words. Picking a random other word of the same topic and part of speech would hit the synonym for about 14 (1/11 of the 48 nouns, 1/7 of the 32 verbs, 1/5 of the 24 adjectives), so 17 is about chance. That is expected: in this corpus a synonym and any other same-topic word of the same part of speech appear in identical contexts. Distributional similarity gives relatedness, not synonymy; [12.5](../05-training-embedding-models/README.md) adds pairs to teach the finer notion.

### Step 6: bidirectional, not causal

Change the last word of a sentence and see which outputs move.

```python
@torch.no_grad()
def output_change(model, words_a, words_b):
    model.eval()
    ha = model.encoder(torch.tensor([vocab.encode(words_a, MAX_LEN)]))
    hb = model.encoder(torch.tensor([vocab.encode(words_b, MAX_LEN)]))
    return (ha - hb).norm(dim=-1)[0, :len(words_a) + 2]

a = "the hot soup boils the pan".split()
b = "the hot soup boils the pot".split()
print("change per position ([CLS], words, [SEP]):", output_change(mlm, a, b).numpy().round(2))
```

```text
change per position ([CLS], words, [SEP]): [0.18 0.43 0.7  0.61 1.92 0.25 1.2  0.23]
```

Every position changes, including [CLS] and the first word: information flows both ways. In a causal decoder the same edit could only change the edited position and the ones after it (exercise 3 checks this).

### Step 7: ALBERT's savings, as a formula and as a measurement

First check the two parameter formulas against modules, then train four models for 3,000 steps each: the BERT-style encoder of Step 3 (width 64, two layers), an ALBERT-style encoder with embedding width 32 and one block shared by both layers, the same with two separate blocks, and an ALBERT with embedding width 16. We score them with the topic test of Step 5.

```python
import numpy as np
from bert_mini import Encoder
from encoder_family import AlbertEncoder, AlbertMLM, encoder_params, block_params

V = len(vocab)
c = BertConfig(V, MAX_LEN, 64, 4, 2)
print("block parameters, formula 12H^2 + 13H:", block_params(64), "| counted:", sum(p.numel() for p in Encoder(c).blocks[0].parameters()))
for name, enc, formula in [("BERT       ", Encoder(c), encoder_params(V, MAX_LEN, 64, 2)),
                           ("ALBERT E=32 shared", AlbertEncoder(c, 32, True), encoder_params(V, MAX_LEN, 64, 2, e=32, shared=True)),
                           ("ALBERT E=32 unshared", AlbertEncoder(c, 32, False), encoder_params(V, MAX_LEN, 64, 2, e=32, shared=False))]:
    print(f"{name:>22}: counted {sum(p.numel() for p in enc.parameters()):>7,}, formula {formula:>7,}")
print("at BERT-base size (V=30000, P=512, H=768, L=12): BERT", f"{encoder_params(30000, 512, 768, 12):,}",
      "| ALBERT E=128 shared", f"{encoder_params(30000, 512, 768, 12, e=128, shared=True):,}")

print(f"{'model':>24} {'parameters':>11} {'MLM loss':>9} {'right topic':>12}")
for name, make in [("BERT, 2 layers", lambda: MaskedLM(c)),
                   ("ALBERT E=32, shared", lambda: AlbertMLM(c, 32, True)),
                   ("ALBERT E=32, unshared", lambda: AlbertMLM(c, 32, False)),
                   ("ALBERT E=16, shared", lambda: AlbertMLM(c, 16, True))]:
    torch.manual_seed(0)
    model = make()
    ls = train_mlm(model, train_ids, vocab.mask, SPECIAL, steps=3000)
    print(f"{name:>24} {sum(p.numel() for p in model.parameters()):>11,} {sum(ls[-100:]) / 100:>9.2f} {masked_topic_accuracy(model, val_sents)[0]:>12.3f}")
```

Expected output:

```text
block parameters, formula 12H^2 + 13H: 49984 | counted: 49984
           BERT       : counted 108,480, formula 108,480
    ALBERT E=32 shared: counted  56,416, formula  56,416
  ALBERT E=32 unshared: counted 106,400, formula 106,400
at BERT-base size (V=30000, P=512, H=768, L=12): BERT 108,489,216 | ALBERT E=128 shared 11,094,016
                   model  parameters  MLM loss  right topic
          BERT, 2 layers     112,887      1.39        1.000
     ALBERT E=32, shared      58,679      1.60        1.000
   ALBERT E=32, unshared     108,663      2.05        0.540
     ALBERT E=16, shared      54,487      2.10        0.284
```

Both formulas agree with the counted parameters to the digit. At BERT-base size (30,000-word vocabulary, 512 positions, width 768, 12 layers) the encoder has 108.5 million parameters with BERT's recipe and 11.1 million with ALBERT's factorised embedding (E = 128) and one shared block, about a tenth: the embedding and position tables shrink from 23.4 M to 4.0 M and eleven of twelve blocks disappear. Remember that the shared model still runs twelve layers per input, so its compute is unchanged.

On the toy language the shared two-layer ALBERT with E = 32 gets within reach of BERT (MLM loss 1.60 against 1.39, topic accuracy 1.000 on both) with 52% of the parameters. The other two ALBERT models are a warning rather than a result: after 3,000 steps the unshared E = 32 model and the E = 16 model were still stuck at a loss of about 2.1 (an early plateau, topic accuracy 0.54 and 0.28), which models of this kind leave after a random number of steps. Each row is a single seed, so do not read the ordering of the ALBERT variants (the unshared model has more parameters and did worse) as a finding. The reliable facts are the parameter formulas and that sharing one block across layers is a workable trade at small scale.

### Step 8: ELECTRA's labels and discriminator

The generator is a one-layer MLM of width 32; the discriminator is a two-layer encoder of width 64 with one output per token. First one batch by hand, to see how the labels are built, then 3,000 joint training steps.

```python
from encoder_family import Discriminator, electra_corrupt, electra_losses, train_electra
from sklearn.metrics import roc_auc_score

torch.manual_seed(0)
gen = MaskedLM(BertConfig(V, MAX_LEN, 32, 2, 1))
disc = Discriminator(BertConfig(V, MAX_LEN, 64, 4, 2))
g = torch.Generator().manual_seed(1)
masked, labels = mask_tokens(train_ids[:2], vocab.mask, V, SPECIAL, g, p=0.3)
chosen = labels != -100
with torch.no_grad():
    corrupted, replaced = electra_corrupt(train_ids[:2], gen(masked), chosen, g)     # an untrained generator: random words
for i in range(2):
    print("original :", " ".join(vocab.decode(train_ids[i])).replace(" [PAD]", ""))
    print("repaired :", " ".join(vocab.decode(corrupted[i])).replace(" [PAD]", ""))
    print("labels   :", " ".join(str(int(r)) for r in replaced[i][train_ids[i] != vocab.pad]))

hist = np.array(train_electra(gen, disc, train_ids, vocab.mask, SPECIAL, steps=3000))
print(f"generator MLM loss {hist[:50, 0].mean():.2f} -> {hist[-100:, 0].mean():.2f}; discriminator loss {hist[:50, 1].mean():.3f} -> {hist[-100:, 1].mean():.3f}")

g = torch.Generator().manual_seed(5)
masked, labels = mask_tokens(val_ids, vocab.mask, V, SPECIAL, g)
with torch.no_grad():
    corrupted, replaced = electra_corrupt(val_ids, gen(masked), labels != -100, g)
    score = disc(corrupted)
real = val_ids > 4
rate = replaced[real].mean().item()
print(f"replaced tokens: {rate:.3f} of real tokens; entropy of that base rate: {-(rate * math.log(rate) + (1 - rate) * math.log(1 - rate)):.3f} nats")
print(f"discriminator AUC for 'replaced': {roc_auc_score(replaced[real].numpy(), score[real].numpy()):.3f}")
topic = lambda t: WORD_TOPIC.get(vocab.itos[int(t)], "-")
same = torch.tensor([[topic(a) == topic(b) for a, b in zip(r1, r2)] for r1, r2 in zip(val_ids, corrupted)])
for name, m in [("original token         ", real & (replaced == 0)),
                ("replaced, same topic   ", real & (replaced == 1) & same),
                ("replaced, other topic  ", real & (replaced == 1) & ~same)]:
    print(f"mean logit, {name}: {score[m].mean():+.2f}  (n = {int(m.sum())})")
```

Expected output:

```text
original : [CLS] the tune tapes near the quiet album [SEP]
repaired : [CLS] game tune tapes band the quiet album [SEP]
labels   : 0 1 0 0 1 0 0 0 0
original : [CLS] the chilly sky freezes the forecast [SEP]
repaired : [CLS] the chilly sky freezes the forecast [SEP]
labels   : 0 0 0 0 0 0 0 0
generator MLM loss 3.99 -> 1.43; discriminator loss 0.408 -> 0.255
replaced tokens: 0.092 of real tokens; entropy of that base rate: 0.308 nats
discriminator AUC for 'replaced': 0.689
mean logit, original token         : -4.22  (n = 3092)
mean logit, replaced, same topic   : -1.88  (n = 307)
mean logit, replaced, other topic  : -1.82  (n = 8)
```

The first example shows the label construction: the two chosen positions got random words from the untrained generator, both differ from the original, so both are labelled 1; the second sentence had no chosen position and every label is 0. Every real token of every sentence gets a label, which is 100% of the positions against MLM's 15%.

After training, the generator's MLM loss falls from 3.99 to 1.43 and the discriminator's loss from 0.408 to 0.255, below the 0.308 nats that predicting the base rate (9.2% replaced) for every token would cost, so it has learned something: its ranking of replaced against original tokens has an AUC of 0.69 (0.5 is chance). Accuracy would be a poor measure here: the discriminator's logits are negative for nearly all tokens (mean −4.22 for originals, −1.88 for replaced ones), so at a 0.5 threshold it predicts "original" every time and scores the same 90.8% as the majority class. This task is hard on purpose, or rather by accident: the generator is good at topics, so 307 of the 315 replaced tokens in validation are words of the *same* topic as the original (grammatical and plausible), and only 8 are from another topic. Discriminators in real ELECTRA face much more detectable errors on average; to see the method's advantage over MLM you need real data and long training, which this toy cannot show.

### Step 9: DeBERTa's three score terms

`DisentangledAttention` computes the three terms with relative-distance indices (clipped at ±3 here) and sums them. On a sequence in which every token is the same word, the content term is constant, so any structure left in the score matrix comes from the position terms alone.

```python
from encoder_family import DisentangledAttention

torch.manual_seed(0)
att = DisentangledAttention(d_model=8, n_heads=2, max_rel=3).eval()
print("relative distance index d(i, j) = clip(i - j, -3, 2) + 3, for 5 positions:")
print(att.rel_index(5))
same_word = torch.randn(1, 1, 8).expand(1, 6, 8).contiguous()
with torch.no_grad():
    sc = att.scores(same_word)[0, 0]
print("scores for six identical tokens (head 0), rounded:")
print(sc.numpy().round(2))
print("constant along every diagonal (depends only on i - j):",
      all(bool(torch.allclose(torch.diagonal(sc, k), torch.diagonal(sc, k)[0].expand_as(torch.diagonal(sc, k)), atol=1e-5)) for k in range(-2, 3)))

# written out term by term for one pair (i, j) = (1, 4) against the vectorised result
x = torch.randn(1, 6, 8)
with torch.no_grad():
    i, j, dh = 1, 4, 4
    qc, kc = att.qc(x[0])[:, :dh], att.kc(x[0])[:, :dh]
    qr, kr = att.qr(att.rel.weight)[:, :dh], att.kr(att.rel.weight)[:, :dh]
    d_ij, d_ji = max(min(i - j, 2), -3) + 3, max(min(j - i, 2), -3) + 3
    terms = (qc[i] @ kc[j]).item(), (qc[i] @ kr[d_ij]).item(), (kc[j] @ qr[d_ji]).item()
    print("c2c, c2p, p2c:", [round(t, 3) for t in terms], "| sum / sqrt(3 d_h):", round(sum(terms) / math.sqrt(3 * dh), 4),
          "| vectorised:", round(att.scores(x)[0, 0, i, j].item(), 4))
```

Expected output:

```text
relative distance index d(i, j) = clip(i - j, -3, 2) + 3, for 5 positions:
tensor([[3, 2, 1, 0, 0],
        [4, 3, 2, 1, 0],
        [5, 4, 3, 2, 1],
        [5, 5, 4, 3, 2],
        [5, 5, 5, 4, 3]])
scores for six identical tokens (head 0), rounded:
[[ 0.03 -0.05 -0.25 -0.19 -0.19 -0.19]
 [-0.16  0.03 -0.05 -0.25 -0.19 -0.19]
 [-0.4  -0.16  0.03 -0.05 -0.25 -0.19]
 [ 0.05 -0.4  -0.16  0.03 -0.05 -0.25]
 [ 0.05  0.05 -0.4  -0.16  0.03 -0.05]
 [ 0.05  0.05  0.05 -0.4  -0.16  0.03]]
constant along every diagonal (depends only on i - j): True
c2c, c2p, p2c: [-0.893, -0.464, -0.815] | sum / sqrt(3 d_h): -0.627 | vectorised: -0.627
```

The index matrix shows the clipping: every distance of 3 or more to the left maps to bucket 0 and 3 or more to the right to bucket 5, so far-away tokens all look alike. With six identical words the content term is the same for every pair, and what remains varies only with i − j: each diagonal is constant (the check prints True), and the last column's −0.19 repeats because those pairs are all in the clipped bucket. Below the matrix, one pair is computed term by term: content-to-content −0.893, content-to-position −0.464, position-to-content −0.815; their sum divided by √(3·4) equals the vectorised score (−0.627). These scores replace the single QKᵀ/√d of Step 3's attention; everything after the scores (softmax, values, output projection) is as before. Because the position terms depend on i − j only, a DeBERTa-style layer has no notion of "this is position 7", only of "this is 3 to my left".

### Step 10: span corruption and a small encoder-decoder

`span_corrupt(tokens, rate, mean_span, sentinel0, eos, rng)` picks n_noise = round(rate · length) tokens to hide, splits them into about n_noise / mean_span spans at random places, and returns the corrupted input and the target. Our sentences are only 5 to 10 words, so we use a rate of 25% and a mean span of 2 (T5 uses 15% and 3 on long text). First the objective, including the reconstruction check and the corrupted fraction.

```python
import sys
sys.path.insert(0, "../../09-architectures/05-transformer-from-scratch/src")     # chapter 9.5's code
from span_corruption import span_corrupt, reconstruct, pad

words = [[i for i in row.tolist() if i > 4] for row in train_ids]         # word ids without [CLS], [SEP], [PAD]
val_words = [[i for i in row.tolist() if i > 4] for row in val_ids]
S0, N_SENT = V, 8
EOS, BOS, V_ALL = V + N_SENT, V + N_SENT + 1, V + N_SENT + 2
show = lambda t: " ".join(vocab.itos[x] if x < V else (f"<s{x - S0}>" if x < EOS else "<eos>") for x in t)
rng = torch.Generator().manual_seed(0)
for w in words[:3]:
    inp, tgt = span_corrupt(w, 0.25, 2.0, S0, EOS, rng)
    print("input :", show(inp), "\ntarget:", show(tgt))
    assert reconstruct(inp, tgt, S0, N_SENT, EOS) == w
noise = total = 0
for w in words:
    inp, tgt = span_corrupt(w, 0.25, 2.0, S0, EOS, rng)
    noise += len(tgt) - 1 - sum(t >= S0 for t in inp)
    total += len(w)
print(f"reconstruction restored the original in all examples; corrupted fraction over {len(words)} sentences: {noise / total:.3f} (rate 0.25)")
```

Expected output:

```text
input : the tune <s0> the quiet album 
target: <s0> tapes near <eos>
input : the chilly sky freezes <s0> 
target: <s0> the forecast <eos>
input : <s0> chills near the dark heavens here 
target: <s0> the sky <eos>
reconstruction restored the original in all examples; corrupted fraction over 4000 sentences: 0.293 (rate 0.25)
```

Now train chapter 9.5's `Seq2SeqTransformer` (two layers each side, width 64) on this objective for 2,000 steps, and evaluate on the validation sentences: whether the generated target has the right *shape* (the same sentinels and span lengths as the true target) and whether the content words it filled in have the right topic or are exactly the original words. Then compare the cost with the masked-word encoder of Step 3 per forward pass (multiplications counted with PyTorch's FLOP counter).

```python
from transformer_tiny import Seq2SeqTransformer
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
seq2seq = Seq2SeqTransformer(V_ALL, d_model=64, n_heads=4, d_ff=128, n_layers=2)
opt = torch.optim.AdamW(seq2seq.parameters(), lr=2e-3, weight_decay=0.01)
rng = torch.Generator().manual_seed(0)
losses = []
for step in range(2000):
    idx = torch.randint(0, len(words), (64,), generator=rng).tolist()
    pairs = [span_corrupt(words[i], 0.25, 2.0, S0, EOS, rng) for i in idx]
    src, tgt = pad([p[0] for p in pairs], 12), pad([p[1] for p in pairs], 12)
    tgt_in = torch.cat([torch.full((64, 1), BOS), tgt[:, :-1]], 1)
    loss = torch.nn.functional.cross_entropy(seq2seq(src, tgt_in).reshape(-1, V_ALL), tgt.reshape(-1), ignore_index=0)
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())
print(f"parameters {sum(p.numel() for p in seq2seq.parameters()):,}; loss first 50 steps {np.mean(losses[:50]):.2f}, last 100 {np.mean(losses[-100:]):.2f}")

rng = torch.Generator().manual_seed(9)
pairs = [span_corrupt(w, 0.25, 2.0, S0, EOS, rng) for w in val_words]
src = pad([p[0] for p in pairs], 12)
with torch.no_grad():
    pred = seq2seq.eval().greedy_decode(src, BOS, 12).tolist()
shape_ok = same_topic = exact = n_words = n_content = 0
for (inp, tgt), p in zip(pairs, pred):
    p = p[:p.index(EOS) + 1] if EOS in p else p
    mark = lambda t: [x if x >= S0 else -1 for x in t]                  # sentinels and eos kept, words blanked
    shape_ok += mark(p) == mark(tgt)
    if len(p) == len(tgt):
        for a, b in zip(p, tgt):
            if b < S0:
                n_words += 1
                exact += a == b
                if vocab.itos[b] in WORD_TOPIC:                         # content words (not "the", "and", ...) have a topic
                    n_content += 1
                    same_topic += a < V and WORD_TOPIC.get(vocab.itos[a]) == WORD_TOPIC[vocab.itos[b]]
print(f"validation: target has the right sentinels and span lengths for {shape_ok / len(pairs):.3f} of sentences")
print(f"filled-in words (where the shape is right): exact word {exact / n_words:.3f} of {n_words}; right topic for {same_topic / n_content:.3f} of {n_content} content words")

def macs(f):
    with FlopCounterMode(display=False) as fc:
        f()
    return fc.get_total_flops() // 2
batch_src, batch_tgt = pad([p[0] for p in pairs[:64]], 12), pad([p[1] for p in pairs[:64]], 12)
batch_in = torch.cat([torch.full((64, 1), BOS), batch_tgt[:, :-1]], 1)
mlm_net = MaskedLM(cfg)
print(f"multiplications per forward pass of 64 sentences: encoder-decoder {macs(lambda: seq2seq(batch_src, batch_in)):,}, "
      f"MLM encoder (Step 3) {macs(lambda: mlm_net(val_ids[:64])):,}")
print(f"supervised target tokens per sentence: encoder-decoder {(batch_tgt > 0).sum().item() / 64:.1f} "
      f"(sentinels and <eos> included), MLM {0.15 * (val_ids[:64] > 4).sum().item() / 64:.1f} (15% of the words)")
```

Expected output:

```text
parameters 192,577; loss first 50 steps 2.77, last 100 0.72
validation: target has the right sentinels and span lengths for 1.000 of sentences
filled-in words (where the shape is right): exact word 0.431 of 1000; right topic for 1.000 of 586 content words
multiplications per forward pass of 64 sentences: encoder-decoder 139,247,616, MLM encoder (Step 3) 86,851,584
supervised target tokens per sentence: encoder-decoder 4.0 (sentinels and <eos> included), MLM 1.0 (15% of the words)
```

The corrupted fraction is 0.293, not 0.25: with sentences of 5 to 9 words, round(0.25 · length) rounds up (1.75 to 2) and hides 2 of 7 words; on long text it is close to the rate, as the test in `tests/test_span_corruption.py` checks for 15% on 40-token sequences. The three examples show the format: sentinels in order in both strings, and the target is the hidden words, each run behind its sentinel, then `<eos>`.

After 2,000 steps (the loss fell from 2.77 to 0.72), every one of the 500 validation targets has the right shape, that is the right sentinels and span lengths: the format is learned completely. Of the 1,000 words the model had to fill in, 43% are exactly the original and the topic is right for all 586 content words, the same pattern as the masked-word test of Step 5: the topic is determined by the context, the particular synonym or adjective is not. Per forward pass of 64 sentences the encoder-decoder (192,577 parameters) uses 139 million multiplications and the MLM encoder of Step 3 (112,887 parameters) 87 million, 1.6 times as many. On the validation set the encoder-decoder hides 2.0 words per sentence (its target also holds sentinels and <eos>, the easy tokens), against about 1.0 predicted word per sentence for MLM at 15%, so per hidden word the encoder-decoder costs 1.09 million multiplications and the MLM encoder 1.34 million: span corruption gets about twice as many supervised words per sentence for 1.6 times the compute. The comparison is only roughly fair (the two models differ in size, and the MLM head scores every position against the whole vocabulary); the T5 authors' argument is the same: short targets keep the decoder cheap, so the encoder-decoder is not much more expensive per token than an encoder-only model.

## Use it

Our attention layer is standard multi-head attention with a key-padding mask. PyTorch's `nn.MultiheadAttention` computes the same thing given the same weights:

```python
from bert_mini import SelfAttention

torch.manual_seed(0)
ours = SelfAttention(cfg)
ref = torch.nn.MultiheadAttention(cfg.d_model, cfg.n_heads, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(ours.qkv.weight)
    ref.in_proj_bias.copy_(ours.qkv.bias)
    ref.out_proj.weight.copy_(ours.out.weight)
    ref.out_proj.bias.copy_(ours.out.bias)
x = torch.randn(3, MAX_LEN, cfg.d_model)
pad = torch.zeros(3, MAX_LEN, dtype=torch.bool)
pad[:, 9:] = True                                   # the last 3 positions are padding
mine = ours(x, pad)
theirs, _ = ref(x, x, x, key_padding_mask=pad)
print("outputs match to 1e-5:", (mine - theirs).abs().max().item() < 1e-5)
```

```text
outputs match to 1e-5: True
```

In practice you load a pretrained encoder instead of training one. With Hugging Face `transformers` (optional, downloads about 400 MB, so it does not run in the book):

```python
# no-run
from transformers import pipeline
fill = pipeline("fill-mask", model="bert-base-uncased")
for r in fill("The hot [MASK] boiled on the stove."):
    print(r["token_str"], round(r["score"], 3))   # expected: words such as water, coffee, soup (not run here)
```

Encoder families you will meet: BERT and RoBERTa (general), DistilBERT (a smaller distilled BERT, see [12.17](../17-distillation/README.md)), DeBERTa (better position handling), and sentence-embedding models built on them ([12.5](../05-training-embedding-models/README.md)).

## Common mistakes

- **Computing the MLM loss on every position.** The loss must use only the chosen positions (labels −100 elsewhere). Including the visible tokens rewards copying the input.
- **Forgetting the padding mask.** Without it, real tokens attend to [PAD] vectors, and the output for a sentence depends on how much padding its batch needed.
- **Masking special tokens.** [CLS], [SEP] and [PAD] are never targets; predicting them teaches nothing.
- **Using BERT to generate text.** An encoder predicts blanks given both sides; it has no left-to-right factorisation of P(text) and is a poor generator. Use a decoder for generation.
- **Masking once, up front.** Re-draw the mask every time a sequence is used ("dynamic masking", as in RoBERTa and in `train_mlm`), or the model sees the same blanks every epoch.

## Summary

- An encoder is a Transformer without the causal mask: every token sees the whole input, which suits understanding tasks.
- MLM: pick 15% of tokens; replace 80% with [MASK], 10% with a random token, keep 10%; predict the originals, loss on those positions only.
- BERT input: [CLS] A [SEP] (B [SEP]), with token, position and segment embeddings; [CLS] summarises the input.
- MLM learns which words fit which contexts, so related words get similar embeddings (distributional hypothesis), with no labels.
- Encoders are pretrained once and fine-tuned for classification, tagging and retrieval (12.4, 12.5).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., Soricut, R. (2020). ALBERT: a lite BERT for self-supervised learning of language representations. *ICLR 2020*. https://arxiv.org/abs/1909.11942
- Clark, K., Luong, M.-T., Le, Q. V., Manning, C. D. (2020). ELECTRA: pre-training text encoders as discriminators rather than generators. *ICLR 2020*. https://arxiv.org/abs/2003.10555
- He, P., Liu, X., Gao, J., Chen, W. (2021). DeBERTa: decoding-enhanced BERT with disentangled attention. *ICLR 2021*. https://arxiv.org/abs/2006.03654
- Warner, B., et al. (2024). Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference (ModernBERT). https://arxiv.org/abs/2412.13663
- Raffel, C., et al. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research* 21(140). https://arxiv.org/abs/1910.10683
- Lewis, M., et al. (2020). BART: denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. *ACL 2020*. https://arxiv.org/abs/1910.13461
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 15, "Transformers for Natural Language Processing and Chatbots".
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: pre-training of deep bidirectional Transformers for language understanding. *NAACL-HLT 2019*. https://doi.org/10.18653/v1/N19-1423
- Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., Stoyanov, V. (2019). RoBERTa: a robustly optimized BERT pretraining approach. https://arxiv.org/abs/1907.11692
- Harris, Z. S. (1954). Distributional structure. *Word*, 10(2–3), 146–162. https://doi.org/10.1080/00437956.1954.11659520
- Salazar, J., Liang, D., Nguyen, T. Q., Kirchhoff, K. (2020). Masked language model scoring. *ACL 2020*. https://doi.org/10.18653/v1/2020.acl-main.240 (exercise 4)
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapters 1, 4 and 11.
