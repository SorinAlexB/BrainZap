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

## Build it

We need text where we can check what the model learned, so we use a small synthetic language defined in [`src/toy_topics.py`](src/toy_topics.py): sentences about four topics (food, sport, weather, music) built from 104 content words, plus a few function and filler words. Every content word belongs to one topic and one part of speech, and has one synonym. The encoder is in [`src/bert_mini.py`](src/bert_mini.py). The same language is used in chapters 12.4 to 12.6.

### Step 1: the corpus and vocabulary

```python
import math
import torch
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

- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: pre-training of deep bidirectional Transformers for language understanding. *NAACL-HLT 2019*. https://doi.org/10.18653/v1/N19-1423
- Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., Stoyanov, V. (2019). RoBERTa: a robustly optimized BERT pretraining approach. https://arxiv.org/abs/1907.11692
- Harris, Z. S. (1954). Distributional structure. *Word*, 10(2–3), 146–162. https://doi.org/10.1080/00437956.1954.11659520
- Salazar, J., Liang, D., Nguyen, T. Q., Kirchhoff, K. (2020). Masked language model scoring. *ACL 2020*. https://doi.org/10.18653/v1/2020.acl-main.240 (exercise 4)
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapters 1, 4 and 11.
