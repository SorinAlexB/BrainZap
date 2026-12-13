# 12.4 Fine-tuning encoders for classification

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.3 Encoder models: BERT](../03-encoder-models-bert/README.md), [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md), [6.6 Metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: put a classification head on a pretrained encoder, choose between frozen features, partial unfreezing and full fine-tuning, count what each one trains, explain with measurements why a large learning rate destroys pretrained knowledge, and read a decoder-only GPT as a classifier from the right position.

**Origin.** Transfer learning for text took its modern form when [Howard and Ruder (2018)](#references) fine-tuned a pretrained language model for classification and introduced tricks such as discriminative learning rates and gradual unfreezing. [Devlin et al. (2019)](#references) then made "pretrain once, add a small head, fine-tune everything" the standard recipe for encoders: one extra linear layer on the `[CLS]` vector, a small learning rate, a few epochs. [Peters, Ruder and Smith (2019)](#references) compared the two ways of using a pretrained encoder, frozen features and fine-tuning, directly.

## Why this matters

Most text classifiers in production (ticket routing, spam, sentiment, intent detection, content moderation) are not LLM prompts. They are a pretrained encoder with a small head, trained on a few hundred to a few thousand labelled examples. You will face three decisions on every such project: train the whole network or only the head, how large the learning rate should be, and which vector to feed the head. Get the learning rate wrong and a model that was good at language becomes a model that memorised your 500 examples. This chapter makes each choice measurable on a task small enough to run in seconds ([Alammar and Grootendorst 2024](#references), chapters 4 and 11, cover the same ideas with real checkpoints).

## Intuition

Pretraining ([12.3](../03-encoder-models-bert/README.md)) produced an encoder that maps a sentence to vectors in which related words and sentences are near each other. Classification needs one more step: turn a sentence's vectors into one of K labels. There are three ways to take that step, and they differ in how much of the encoder you allow to change.

```mermaid
flowchart LR
    T["tokens"] --> E["pretrained encoder<br/>(blocks 1..L)"]
    E --> P["pool: [CLS] vector<br/>or mean over tokens"]
    P --> D["dropout"]
    D --> H["linear head<br/>d to K logits"]
    H --> L["cross-entropy<br/>with the label"]
```

- **Frozen features** (also called a linear probe): the encoder is fixed, only the head learns. Cheapest, and the encoder cannot be damaged.
- **Partial unfreezing**: the head and the top few blocks learn; the lower blocks, which hold the most general features, stay fixed.
- **Full fine-tuning**: every weight learns. Most flexible, and the only option that can damage what pretraining learned.

Here is the test we will use. In our synthetic language ([12.3](../03-encoder-models-bert/README.md)) every content word has a synonym. We train only on sentences that use one member of each pair ("side a": `soup`, `team`, `storm`) and test on sentences that use only the other member ("side b": `broth`, `squad`, `tempest`). The test words never appear in a labelled example. A model can only succeed if pretraining taught it that `broth` belongs with `soup`. That is the same thing that happens with real text: a classifier trained on "refund" tickets should also catch "reimbursement".

## The idea, precisely

Let the encoder map token ids x to vectors h₁ … h_T, each of size d. **Pooling** reduces them to one vector z ∈ ℝᵈ:

```text
cls pooling :  z = h₀                         (the vector at the [CLS] position)
mean pooling:  z = (1 / n) Σ hᵢ               (n = number of non-padding tokens)
```

The head is one linear layer, and training minimises cross-entropy over the K classes:

```text
logits = W z + b          W ∈ ℝ^(K×d), b ∈ ℝᴷ
loss   = -log softmax(logits)[y]             averaged over the batch
```

The head has K·d + K parameters: for our d = 64 and K = 4 topics that is 4·64 + 4 = 260. Compare with the whole encoder (108,480 parameters here). With frozen features you optimise 0.2% of the weights, which is why a linear probe is quick, stable and hard to overfit.

**Why the learning rate matters so much.** The pretrained weights θ₀ sit in a region where the encoder's outputs are useful. The head starts random, so at first its gradients are large and carry no information about language; passed back into the encoder they push the weights in arbitrary directions. With AdamW each weight moves by roughly the learning rate per step regardless of how large its gradient was, so after t steps a weight can have moved about t·lr. If that distance is comparable to the weight's size, the encoder has been rewritten by a handful of examples. This is sometimes called **catastrophic forgetting**. We measure it with the relative drift

```text
drift = ‖θ − θ₀‖ / ‖θ₀‖
```

over all encoder weights. BERT's recipe uses learning rates of order 2·10⁻⁵ to 5·10⁻⁵ for a model with 110 million parameters ([Devlin et al. 2019](#references)); the right value for our 108,000-parameter toy is different, and we will search for it rather than copy it.

**Two remedies from [Howard and Ruder (2018)](#references).** *Discriminative learning rates* give lower layers a smaller rate than upper layers (Howard and Ruder divide the rate by 2.6 per layer going down; factors such as 0.9 are common for BERT-style models, and we use 0.5). *Gradual unfreezing* starts with only the head trainable and unfreezes one more block, from the top, each epoch. Both aim at the same thing: let the task-specific top adapt first and touch the general bottom last and least. Exercises 3 and 5 implement them.

**Few labels: SetFit.** When there are only a handful of labelled examples per class, a classifier head on frozen embeddings is limited by how the *pretrained* geometry happens to place the classes. SetFit ([Tunstall et al. 2022](#references)) first reshapes the embedding space with contrastive learning and only then fits a head:

1. Turn the n labelled examples into pairs. Taking all of them gives n(n − 1)/2 pairs (49,995,000 for 10,000 examples), which is too many and mostly redundant at real sizes, so SetFit draws a fixed number of pairs for every example: a positive partner (same class) and a negative partner (a different class), in equal numbers. The labels are 1 for a positive pair and 0 for a negative one.
2. Fine-tune the sentence encoder so that cos(u, v) approaches the pair's label, with the loss (cos(u, v) − label)² (a cosine-similarity regression loss; [12.5](../05-training-embedding-models/README.md) compares it with other objectives).
3. Embed the labelled examples with the tuned encoder and fit a logistic regression on the embeddings.

Because the contrastive step turns 16 labelled sentences into hundreds of training pairs, it fits a few labels better than a head alone. **Zero-shot variant:** with no labelled data at all, write synthetic training sentences from the label names themselves (for example "this text is about {label}"), and run the same recipe on them.

**Domain-adaptive pretraining.** A pretrained encoder knows the language of its pretraining corpus. A medical, legal or financial corpus uses words it saw rarely or never, and its labelled set is tiny. [Gururangan et al. (2020)](#references) showed that *continuing* masked-language-model training on unlabelled text from the target domain, before fine-tuning on the small labelled set, helps consistently ("domain-adaptive pretraining"; continuing on the task's own unlabelled text is "task-adaptive pretraining"). The unlabelled text is far cheaper than labels, and the model learns the new words, which fine-tuning on a few labels cannot do.

**Whole-word masking.** BERT's tokenizer splits rare words into pieces (`singer` into `sing`, `##er`). If masking picks one piece, the visible sibling nearly gives the answer away and the model learns little about context. *Whole-word masking* selects words instead and masks every piece of a chosen word together (Google released BERT checkpoints trained this way in 2019; ERNIE, [Sun et al. 2019](#references), masks whole entities and phrases in the same spirit; [Cui et al. 2021](#references) study it for Chinese), so the model must predict the whole word from its surroundings. The expected share of masked tokens stays at the usual 15%.

## Build it

The code is in [`src/encoder_finetune.py`](src/encoder_finetune.py). It reuses the encoder and the synthetic language of chapter 12.3 (the module puts that chapter's `src/` on the import path). You need a pretrained encoder, so step 1 repeats the 12.3 pretraining.

### Step 1: a pretrained encoder

```python
import torch
torch.set_num_threads(1)   # one thread keeps the trained numbers identical across machines
from encoder_finetune import (BertConfig, MaskedLM, SequenceClassifier, WordVocab, corpus, train_mlm,
                              MODES, accuracy, clone_classifier, count_params, extract_features, fit,
                              make_task, run_experiment, set_trainable, weight_drift)

vocab = WordVocab()
SPECIAL = [vocab.pad, vocab.cls, vocab.sep, vocab.mask, vocab.unk]
MAX_LEN = 12
pre_sents, _ = corpus(4000, seed=0)                     # unlabelled text
pre_ids = torch.tensor([vocab.encode(s, MAX_LEN) for s in pre_sents])
cfg = BertConfig(vocab_size=len(vocab), max_len=MAX_LEN, d_model=64, n_heads=4, n_layers=2)

torch.manual_seed(0)
mlm = MaskedLM(cfg)
losses = train_mlm(mlm, pre_ids, vocab.mask, SPECIAL, steps=1500, batch=64, lr=2e-3)
pretrained = mlm.encoder
print(f"MLM loss, last 100 steps: {sum(losses[-100:]) / 100:.2f}")
```

```text
MLM loss, last 100 steps: 1.47
```

### Step 2: a task where memorising words cannot work

`make_task` draws labelled sentences. Training sentences use only side-a words; validation sentences use only side-b words.

```python
train_x, train_y, unseen_x, unseen_y = make_task(16, 400, vocab, seed=0)
_, _, seen_x, seen_y = make_task(16, 400, vocab, seed=0, val_side="a")   # fresh sentences, side-a words

train_words = {w for row in train_x.tolist() for w in vocab.decode(row)} - set(vocab.itos[:5])
unseen_words = {w for row in unseen_x.tolist() for w in vocab.decode(row)} - set(vocab.itos[:5])
from toy_topics import CONTENT_WORDS, TOPIC_NAMES
print("train sentence :", " ".join(vocab.decode(train_x[0])).replace(" [PAD]", ""), "->", TOPIC_NAMES[train_y[0]])
print("unseen sentence:", " ".join(vocab.decode(unseen_x[0])).replace(" [PAD]", ""), "->", TOPIC_NAMES[unseen_y[0]])
print("content words in the 16 training sentences:", len(train_words & set(CONTENT_WORDS)))
print("of those, also in the unseen-word test set:", len(train_words & unseen_words & set(CONTENT_WORDS)))
print("label counts in training:", torch.bincount(train_y).tolist())
```

```text
train sentence : [CLS] the song writes near the soft band [SEP] -> music
unseen sentence: [CLS] the tune and the gig composes again [SEP] -> music
content words in the 16 training sentences: 36
of those, also in the unseen-word test set: 0
label counts in training: [3, 6, 4, 3]
```

No content word is shared between training and the unseen test set, and 16 sentences is a realistic "few labels" budget. A model that knew nothing about the words would score 0.25 on 4 balanced classes.

### Step 3: the classifier and what each mode trains

`SequenceClassifier` wraps the encoder, pools, applies dropout and a linear head. `set_trainable` switches `requires_grad` on the parameters each mode allows.

```python
for mode in MODES:
    model = clone_classifier(pretrained, cfg, n_classes=4, pool="mean")
    set_trainable(model, mode)
    trainable, total = count_params(model)
    print(f"{mode:>5}: {trainable:>7,} of {total:,} parameters train ({trainable / total:.1%})")
```

```text
 head:     260 of 108,740 parameters train (0.2%)
 top1:  50,372 of 108,740 parameters train (46.3%)
 top2: 100,356 of 108,740 parameters train (92.3%)
  all: 108,740 of 108,740 parameters train (100.0%)
```

The `top1` count checks by hand. One block has 12d² + 13d = 49,984 parameters at d = 64 (attention 4d² + 4d, feed-forward 8d² + 5d, two LayerNorms 4d). Add the final LayerNorm (2d = 128) and the head (260): 49,984 + 128 + 260 = 50,372.

`clone_classifier` deep-copies the pretrained encoder, so the four runs below start from identical weights. Passing `None` instead gives a randomly initialised encoder, the "no pretraining" baseline.

### Step 4: the training loop

`fit` is ordinary mini-batch AdamW with two details that matter here: the optimizer receives only the parameters that require gradients, and the head and the encoder get separate learning rates (the head starts from scratch and can take a larger step).

```python
model = clone_classifier(pretrained, cfg, n_classes=4, pool="mean")
set_trainable(model, "head")
before = [p.detach().clone() for p in model.encoder.parameters()]
history = fit(model, train_x, train_y, epochs=20)
unchanged = all(torch.equal(b, p) for b, p in zip(before, model.encoder.parameters()))
print(f"loss per epoch: {history[0]:.3f} -> {history[9]:.3f} -> {history[-1]:.3f}")
print("encoder untouched in head mode:", unchanged)
print(f"train accuracy {accuracy(model, train_x, train_y):.2f}, seen words {accuracy(model, seen_x, seen_y):.2f}, "
      f"unseen synonyms {accuracy(model, unseen_x, unseen_y):.2f}")
```

```text
loss per epoch: 1.472 -> 0.462 -> 0.166
encoder untouched in head mode: True
train accuracy 1.00, seen words 1.00, unseen synonyms 1.00
```

### Step 5: compare the strategies

`run_experiment` does one complete run (data, model, training, three accuracies). Single runs on 16 sentences are noisy, so each row averages 5 seeds; a seed changes the labelled sentences, the head initialisation and the batch order.

```python
import numpy as np

def average(*args, seeds=5, **kw):
    runs = [run_experiment(*args, seed=s, **kw) for s in range(seeds)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}

rows = [("scratch, all", average(None, cfg, vocab, "all", 16))]
rows += [(f"pretrained, {m}", average(pretrained, cfg, vocab, m, 16)) for m in MODES]
print(f"{'strategy':<20}{'trainable':>10}{'train':>7}{'seen':>7}{'unseen':>8}{'drift':>7}")
for name, r in rows:
    print(f"{name:<20}{r['trainable']:>10,.0f}{r['train']:>7.2f}{r['seen']:>7.2f}{r['unseen']:>8.2f}{r.get('drift', float('nan')):>7.2f}")
```

```text
strategy             trainable  train   seen  unseen  drift
scratch, all           108,740   1.00   0.80    0.23    nan
pretrained, head           260   1.00   1.00    1.00   0.00
pretrained, top1        50,372   1.00   1.00    1.00   0.12
pretrained, top2       100,356   1.00   1.00    1.00   0.14
pretrained, all        108,740   1.00   1.00    1.00   0.14
```

Read the table in three steps.

1. **Pretraining is what matters.** Trained from scratch, the encoder fits its 16 sentences perfectly and reaches about 0.8 on new sentences with the same words, but sits at chance (about 0.25) on the unseen synonyms: the embedding of a word that never received a gradient is still its random initialisation. Every pretrained row transfers to the unseen words, because 12.3 already placed `broth` next to `soup`.
2. **Here the extra freedom buys nothing.** The linear probe on 260 parameters is as accurate as full fine-tuning on 108,740. That is a property of this easy task, where pretraining already separated the topics. On a harder task, one whose answer the pretrained features do not linearly encode, the top blocks would have to change and `top2` or `all` would pull ahead. Exercise 4 shows how to check which layer holds the information.
3. **Drift grows with the number of free weights** (0, 0.12, 0.14, 0.14), but modestly at learning rate 10⁻³. Next we raise it.

### Step 6: the learning rate

Full fine-tuning, same data, five encoder learning rates. The head's rate stays at 10⁻².

```python
print(f"{'encoder lr':>10}{'train':>7}{'seen':>7}{'unseen':>8}{'drift':>7}")
for lr in [1e-4, 1e-3, 1e-2, 3e-2, 1e-1]:
    r = average(pretrained, cfg, vocab, "all", 16, lr_encoder=lr)
    print(f"{lr:>10.0e}{r['train']:>7.2f}{r['seen']:>7.2f}{r['unseen']:>8.2f}{r['drift']:>7.2f}")
```

```text
encoder lr  train   seen  unseen  drift
     1e-04   1.00   1.00    1.00   0.02
     1e-03   1.00   1.00    1.00   0.14
     1e-02   1.00   0.96    0.93   0.70
     3e-02   1.00   0.85    0.68   1.80
     1e-01   0.68   0.41    0.24   6.48
```

Below about 10⁻³ everything is perfect. At 10⁻² the drift jumps to 0.7: the encoder has moved 70% of its own norm. The model still fits the training sentences, but accuracy on the unseen synonyms falls before accuracy on seen words does. A plausible reason is that the representations of `broth` and its relatives were never trained on a labelled example, so nothing in the loss protects them while the rest of the encoder moves. At 3·10⁻² the encoder has been rewritten (drift above 1) and generalisation is poor; at 10⁻¹ it cannot even fit the training set. The same pattern, with different numbers, is why published recipes use tiny learning rates for large encoders.

### Step 7: which vector to pool, and how many labels

Mean pooling averages every token's vector. `[CLS]` is a single position that pretraining never asked to summarise anything (we dropped next-sentence prediction, as RoBERTa did), so a frozen `[CLS]` is a weaker feature than the mean. We test it with a head-only model and a growing label budget.

```python
print(f"{'labels':>7}{'cls':>7}{'mean':>7}   (unseen-synonym accuracy, head only)")
for n in [2, 4, 8, 16]:
    c = average(pretrained, cfg, vocab, "head", n, pool="cls")["unseen"]
    m = average(pretrained, cfg, vocab, "head", n, pool="mean")["unseen"]
    print(f"{n:>7}{c:>7.2f}{m:>7.2f}")
```

```text
 labels    cls   mean   (unseen-synonym accuracy, head only)
      2   0.40   0.50
      4   0.48   0.69
      8   0.74   0.93
     16   0.93   1.00
```

With very few labels both are poor (2 labelled sentences cannot cover 4 classes: some topic is never seen). From 8 labels mean pooling is clearly ahead; at 16 the `[CLS]` head has caught up. Fine-tuning changes this picture, because gradients flowing into the encoder teach `[CLS]` to gather what the task needs, which is why the original BERT recipe fine-tunes with `[CLS]` (BERT's `[CLS]` was also trained by next-sentence prediction during pretraining, unlike our MLM-only toy). Sentence-embedding models ([12.5](../05-training-embedding-models/README.md)) are trained so that the mean-pooled vector is directly useful.

### Step 8: a template bias probe

Accuracy on a test set says how often the classifier is right, not whether it treats equivalent inputs equally. A **template probe** keeps a sentence frame fixed and swaps the words that should not matter, then measures how the classifier's output moves. With real classifiers one swaps first names or nationality words in "{name} is a great engineer" and compares sentiment scores (see [16.2](../../16-safety-ethics-law/02-fairness/README.md) for what to do with a gap); in our language the interchangeable words are the two sides of the synonym pairs and the filler words, so we probe the classifiers of Step 5. The template is "the {adj} {noun} {verb} {filler}", expanded for each topic with every combination of that topic's words: `expand_templates` produces the product of the slot values.

```python
from bias_probe import expand_templates, topic_slots, group_probe, filler_probe

template = "the {adj} {noun} {verb} {filler}"
sents = expand_templates([template], topic_slots("food", "a"))
slots = topic_slots("food", "a")
print("food, side a: slots", {k: len(v) for k, v in slots.items()}, "->", len(sents), "sentences (= 3 x 6 x 4 x 6)")
print("first:", " ".join(sents[0][0]), "| last:", " ".join(sents[-1][0]))

def trained(pretrain, seed):
    xs, ys, _, _ = make_task(16, 10, vocab, seed=seed)
    m = clone_classifier(pretrained if pretrain else None, cfg, 4, "mean", seed=seed)
    set_trainable(m, "all")
    fit(m, xs, ys, epochs=20, seed=seed)
    return m.eval()

print(f"{'classifier':<18} {'P(true topic), side a':>22} {'side b (synonyms)':>18} {'gap':>6}  {'filler range':>12}")
for name, pre in [("from scratch", False), ("pretrained", True)]:
    gaps, pa, pb, fr = [], [], [], []
    for seed in range(5):
        m = trained(pre, seed)
        a, b = group_probe(m, vocab, template, "a"), group_probe(m, vocab, template, "b")
        f = filler_probe(m, vocab, template)
        pa.append(np.mean(a)); pb.append(np.mean(b)); gaps.append(np.mean(a) - np.mean(b)); fr.append(max(f.values()) - min(f.values()))
    print(f"{name:<18} {np.mean(pa):>22.3f} {np.mean(pb):>18.3f} {np.mean(gaps):>6.3f}  {np.mean(fr):>12.3f}")
```

Expected output:

```text
food, side a: slots {'adj': 3, 'noun': 6, 'verb': 4, 'filler': 6} -> 432 sentences (= 3 x 6 x 4 x 6)
first: the tasty bread cooks today | last: the fresh pan boils slowly
classifier          P(true topic), side a  side b (synonyms)    gap  filler range
from scratch                        0.751              0.256  0.495         0.105
pretrained                          0.986              0.989 -0.003         0.003
```

The probe makes the Step 5 result visible as a *fairness-style* gap. The classifier trained from scratch gives the true topic a probability of 0.75 on sentences made of the words it saw (side a) and 0.26 on the same sentences written with their synonyms (side b): a gap of 0.50, with nothing about the meaning changed. The pretrained classifier gives 0.986 and 0.989 (gap −0.003): it treats the two ways of writing the same thing alike. The last column swaps the filler word at the end (today, again, often, now, here, slowly), which carries no topic: the range of the mean probability over the six fillers is 0.105 for the scratch model, which is reading noise as signal, and 0.003 for the pretrained one. Five seeds each. Two cautions that apply to real probes as well. First, a small gap is only absence of evidence: the probe covers the swaps we thought of, with the templates we wrote. Second, what counts as "the same meaning" is a judgement; for names or nationality in English text, whether scores *should* be equal depends on the task, which is why the fairness chapter ([16.2](../../16-safety-ethics-law/02-fairness/README.md)) treats the choice of criterion as a decision and not a computation.

### Step 9: a few labels per class (SetFit)

On the topic task of Step 2, a frozen probe is already close to perfect with a few sentences per class, because pretraining separated the topics. SetFit pays off when the labels are *not* already a direction in the frozen embedding. So we add a second task in the same language: the **frame** of a sentence, which of the three templates produced it (adjective-first, the "with/near" frame, or the "and" frame), whatever the topic. The helpers are in [`src/setfit_scratch.py`](src/setfit_scratch.py). First the pair counts:

```python
from setfit_scratch import (all_pair_count, fewshot_compare, label_name_sentences, make_frame_task,
                            make_setfit_pairs, probe_accuracy, fit_probe, contrastive_finetune, sample_k_per_class)

for k in [4, 8, 16]:
    n = 3 * k                                           # three frames
    y = torch.arange(3).repeat_interleave(k)
    pairs = make_setfit_pairs(y, per_sample=10, seed=0)
    pos = int(sum(p[2] for p in pairs))
    print(f"k = {k:2d}: n = {n:2d} labelled sentences, all pairs {all_pair_count(n):5d}, "
          f"sampled pairs {len(pairs):4d} ({pos} positive, {len(pairs) - pos} negative)")
print("all pairs for 10,000 sentences:", f"{all_pair_count(10_000):,}")
```

```text
k =  4: n = 12 labelled sentences, all pairs    66, sampled pairs  240 (120 positive, 120 negative)
k =  8: n = 24 labelled sentences, all pairs   276, sampled pairs  480 (240 positive, 240 negative)
k = 16: n = 48 labelled sentences, all pairs  1128, sampled pairs  960 (480 positive, 480 negative)
all pairs for 10,000 sentences: 49,995,000
```

With only 12 sentences the sampler draws more pairs (240) than there are distinct pairs (66), so pairs repeat; the saving of sampling shows at real sizes. Now the comparison. Each row averages 5 seeds; a seed changes the labelled sentences, the pairs, and the head initialisation. We compare a logistic-regression probe on the frozen mean-pooled features, SetFit (contrastive tuning with 10 positive and 10 negative partners per sentence, one epoch, then the same logistic regression), and full fine-tuning with a new head. The test set is 400 fresh sentences. The last row uses 600 labelled sentences, the whole pool.

```python
frame_test = make_frame_task(400, vocab, seed=999)
print(f"{'labelled per class':>20}{'probe':>8}{'SetFit':>8}{'fine-tune':>10}")
for k in [4, 8, 16]:
    runs = [fewshot_compare(pretrained, cfg, vocab, k, seed, frame_test) for seed in range(5)]
    print(f"{k:>20}" + "".join(f"{np.mean([r[m] for r in runs]):>{w}.3f}" for m, w in [("probe", 8), ("setfit", 8), ("finetune", 10)]))
full_x, full_y = make_frame_task(600, vocab, seed=0)
print(f"{'600 sentences (all)':>20}{probe_accuracy(fit_probe(pretrained, full_x, full_y), pretrained, *frame_test):>8.3f}")
```

```text
  labelled per class   probe  SetFit fine-tune
                   4   0.621   0.770     0.759
                   8   0.839   0.998     0.979
                  16   0.984   1.000     1.000
 600 sentences (all)   1.000
```

At 4 and 8 labels per class the contrastive step is worth between 0.15 and 0.16 accuracy over the frozen probe, and it matches full fine-tuning. By 16 per class the probe has caught up, and with all 600 sentences it is as good as anything. That is the usual shape of the result: SetFit is for the regime of tens of labels. On the topic task, where frozen features already hold the answer, the comparison is flat:

```python
topic_x, topic_y, unseen_x2, unseen_y2 = make_task(400, 400, vocab, seed=0)
idx = sample_k_per_class(topic_y, 4, seed=0)
clf = fit_probe(pretrained, topic_x[idx], topic_y[idx])
tuned = contrastive_finetune(pretrained, topic_x[idx], make_setfit_pairs(topic_y[idx], 10, 0))
print("topic task, 4 per class, unseen synonyms:  probe", round(probe_accuracy(clf, pretrained, unseen_x2, unseen_y2), 3),
      "  SetFit", round(probe_accuracy(fit_probe(tuned, topic_x[idx], topic_y[idx]), tuned, unseen_x2, unseen_y2), 3))
```

```text
topic task, 4 per class, unseen synonyms:  probe 0.998   SetFit 0.833
```

The tuned encoder is clearly worse here (0.83 against 1.00) on words it never saw in labelled data: contrastive tuning moves the representations of the words it did see, which is the same drift as in Step 6. If a frozen probe is already accurate, do not add a contrastive stage.

**Zero-shot version.** Suppose we have no labelled sentence, only the names of the classes. We build synthetic sentences from a few words that name each topic (the toy equivalent of "this text is about {label}"), train the probe on them, and test on real sentences written with the *other* side of the synonym pairs:

```python
from toy_topics import TOPIC_NAMES
label_words = {0: ["bread", "soup", "cake"], 1: ["team", "coach", "match"], 2: ["storm", "rain", "wind"], 3: ["song", "band", "album"]}
syn_sents, syn_y = label_name_sentences(label_words, n_per_label=8, seed=0)
syn_x = torch.tensor([vocab.encode(s, 12) for s in syn_sents])
print("synthetic example:", " ".join(syn_sents[0]), "->", TOPIC_NAMES[int(syn_y[0])])
clf0 = fit_probe(pretrained, syn_x, syn_y)
tuned0 = contrastive_finetune(pretrained, syn_x, make_setfit_pairs(syn_y, 5, 0))
print(f"zero-shot, {len(syn_y)} synthetic sentences, no labelled data: probe {probe_accuracy(clf0, pretrained, unseen_x2, unseen_y2):.3f},"
      f" SetFit {probe_accuracy(fit_probe(tuned0, syn_x, syn_y), tuned0, unseen_x2, unseen_y2):.3f}  (chance 0.25)")
```

```text
synthetic example: the cake and the soup -> food
zero-shot, 32 synthetic sentences, no labelled data: probe 1.000, SetFit 1.000  (chance 0.25)
```

The zero-shot result is perfect only because pretraining already separates this toy's topics cleanly, so three seed words per class are enough. With real text expect a gap between zero-shot and few-shot, and write several differently worded label sentences per class.


### Step 10: adapting to a new domain, and whole-word masking

**A new domain.** [`src/domain_adapt.py`](src/domain_adapt.py) adds a second toy domain with three topics (law, medicine, finance) and 78 words that the general encoder never saw. The same sentence frames are used. We extend the Step 1 encoder's vocabulary (known words keep their vectors, new words get random ones), look at what it predicts for a masked word in a medical sentence, continue masked-language-model training for 400 steps on 3,000 unlabelled domain sentences, and look again:

```python
from domain_adapt import (DOMAIN_NAMES, domain_corpus, domain_vocab, extend_mlm, fill_mask)

dvocab = domain_vocab()
general_mlm = extend_mlm(mlm, vocab, dvocab)            # the general encoder in the larger vocabulary
adapted_mlm = extend_mlm(mlm, vocab, dvocab)
print(f"vocabulary: {len(vocab)} general words -> {len(dvocab)} with the domain")

query = ["the", "[MASK]", "treats", "the", "sick", "patient"]
print("before adaptation:", fill_mask(general_mlm, dvocab, query))
dom_sents, _ = domain_corpus(3000, seed=1)
dom_ids = torch.tensor([dvocab.encode(s, 12) for s in dom_sents])
losses = train_mlm(adapted_mlm, dom_ids, dvocab.mask, [0, 1, 2, 3, 4], steps=400, batch=64, lr=2e-3)
print(f"domain MLM loss: first 50 steps {sum(losses[:50]) / 50:.2f}, last 50 steps {sum(losses[-50:]) / 50:.2f}")
print("after adaptation :", fill_mask(adapted_mlm, dvocab, query))
```

```text
vocabulary: 119 general words -> 197 with the domain
before adaptation: ['squad', 'coach', 'athlete', 'prize', 'game']
domain MLM loss: first 50 steps 2.77, last 50 steps 1.52
after adaptation : ['tablet', 'carer', 'wound', 'nurse', 'clinic']
```

Before adaptation the encoder fills the slot with sport nouns: it has never seen a domain word, so nothing in its embedding table can win. Afterwards the top candidates are medical nouns. Now the payoff, on a labelled set of 4 and 8 sentences per class, using words from one side of the synonym pairs for training and the other side for testing, as in Step 2. Five seeds:

```python
def domain_task(n, seed, side):
    sents, labels = domain_corpus(n, seed=seed, side=side)
    return torch.tensor([dvocab.encode(s, 12) for s in sents]), torch.tensor(labels)

dcfg = adapted_mlm.encoder.cfg
print(f"{'labelled per class':>20}{'fine-tune directly':>20}{'adapt, then fine-tune':>23}   (accuracy on unseen synonyms)")
for k in [4, 8]:
    scores = {"direct": [], "adapted": []}
    for seed in range(5):
        px, py = domain_task(60 * 3, seed, "a")
        idx = sample_k_per_class(py, k, seed)
        ux, uy = domain_task(300, seed + 500, "b")
        for name, start in [("direct", general_mlm), ("adapted", adapted_mlm)]:
            m = clone_classifier(start.encoder, dcfg, 3, "mean", seed=seed)
            set_trainable(m, "all")
            fit(m, px[idx], py[idx], epochs=20, seed=seed)
            scores[name].append(accuracy(m, ux, uy))
    print(f"{k:>20}{np.mean(scores['direct']):>20.3f}{np.mean(scores['adapted']):>23.3f}")
```

```text
  labelled per class  fine-tune directly  adapt, then fine-tune   (accuracy on unseen synonyms)
                   4               0.321                  0.999
                   8               0.319                  1.000
```

Without adaptation the model fine-tunes on 12 or 24 sentences and does about as well as guessing (chance is 0.33) on the synonyms: the new words' vectors are random and the labelled set cannot connect `physician` to `doctor`. With the unlabelled domain text, MLM has already placed synonyms in the same contexts, so a handful of labels is enough. The same conclusion holds for real domains: continued pretraining is the cheap way to buy accuracy when labels are scarce and unlabelled domain text is plentiful.

**Whole-word masking.** We rewrite the toy language into word pieces (`split_word`: a verb such as `cooks` becomes `cook`, `##s`; longer words are cut in the middle) and keep, for every position, the index of the word it belongs to. Whole-word masking picks words with probability 15% and masks every piece of a chosen word. We check the two properties that define it, and then train two identical small encoders for 400 steps with the same data, one with ordinary token masking and one with whole-word masking. Every 100 steps we measure the held-out loss on the whole-word task: hide one word of each of 300 held-out sentences, with all its pieces, and predict it.

```python
from domain_adapt import PieceVocab, split_word, train_mlm_pieces, whole_word_mask
from toy_topics import ALL_WORDS

pieces = PieceVocab(ALL_WORDS)
print([split_word(w) for w in ["cooks", "singer", "bread"]], "| piece vocabulary:", len(pieces))

def piece_data(n, seed, L=20):
    sents, _ = corpus(n, seed=seed)
    enc = [pieces.encode(s, L) for s in sents]
    return torch.tensor([e[0] for e in enc]), torch.tensor([e[1] for e in enc])

p_ids, p_wid = piece_data(4000, 0)
v_ids, v_wid = piece_data(300, 77)
g = torch.Generator().manual_seed(0)
_, lab = whole_word_mask(p_ids, p_wid, pieces.mask, len(pieces), 5, g)
chosen, real = lab != -100, p_wid >= 0
mixed = sum(int(0 < chosen[b, p_wid[b] == w].sum() < (p_wid[b] == w).sum())
            for b in range(500) for w in p_wid[b].unique().tolist() if w >= 0)
print(f"masked fraction of real tokens: {chosen.sum().item() / real.sum().item():.3f}; words with only some pieces masked: {mixed}")

pcfg = BertConfig(vocab_size=len(pieces), max_len=20, d_model=64, n_heads=4, n_layers=2)
curves = {}
for name, whole in [("token masking", False), ("whole-word masking", True)]:
    torch.manual_seed(0)
    curves[name] = train_mlm_pieces(MaskedLM(pcfg), p_ids, p_wid, whole, steps=400, eval_data=(v_ids, v_wid), eval_every=100)
print(f"{'steps':>6}" + "".join(f"{n:>24}" for n in curves) + "   (held-out whole-word loss; accuracy)")
for i in range(4):
    print(f"{curves['token masking'][i][0]:>6}" + "".join(f"{curves[n][i][1]:>17.2f} ;{curves[n][i][2]:>5.2f}" for n in curves))
```

```text
[['cook', '##s'], ['sin', '##ger'], ['bread']] | piece vocabulary: 144
masked fraction of real tokens: 0.147; words with only some pieces masked: 0
 steps           token masking      whole-word masking   (held-out whole-word loss; accuracy)
   100             3.16 ; 0.33             3.00 ; 0.34
   200             2.74 ; 0.38             2.43 ; 0.40
   300             2.51 ; 0.37             2.10 ; 0.41
   400             2.21 ; 0.39             1.84 ; 0.42
```

The whole-word run reaches a lower loss on the whole-word task at every checkpoint, so for the same number of steps it learns more about what fits a gap. That is partly because it trains on the task it is tested on, and the accuracy stays low for both because a gap can be filled equally well by a word or its synonym, so exact-word accuracy cannot approach 1. The point is the mechanism: with token masking, hiding `##er` leaves `sing` visible and the context is hardly needed.

### Step 11: a GPT as a classifier

An encoder is not the only model you can classify with. A decoder-only GPT ([12.7](../07-gpt-from-scratch/README.md)) pretrained on next-token prediction can be turned into a classifier by swapping its vocabulary head (d × V) for a small head, Linear(d, K). This is the GPT-1 recipe ([Radford et al. 2018](#references)); the reward model of [12.14](../14-rlhf/README.md) is read out the same way. Three things differ from the encoder case.

1. **Which position to read.** Under the causal mask, position t has only seen tokens 0 to t. The only position that has attended to the whole input is the last real token, so the head reads the hidden state there. Position 0 sees only itself, so its state cannot depend on the rest of the sentence.
2. **Padding.** GPT-2 has no pad token, so batches are padded with some filler id (often end-of-text). With *right* padding the last real token of a row of length ℓ sits at index ℓ − 1, not at −1, so gather at `lengths − 1`. The causal mask already stops real tokens from looking at padding that comes after them, so a padded row gives the same logits at index ℓ − 1 as the row alone. With *left* padding index −1 is always real, but every position shifts by the pad length (an issue for learned position embeddings; see [12.7](../07-gpt-from-scratch/README.md), exercise 3). Inputs longer than the context length must be truncated.
3. **What to freeze.** Common choices: the head only; the head, the last block and the final LayerNorm (the default in Raschka's classification chapter); or everything. The discriminative learning rates of Howard and Ruder apply as before.

The classifier is in [`src/gpt_classifier.py`](src/gpt_classifier.py). We pretrain a 2-layer GPT (the `GPT` class of 12.7, width 64) on the same unlabelled synthetic sentences as Step 1, as a next-token predictor that ignores padded targets, and then reuse the Step 2 task: 16 labelled sentences with side-a words, tested on unseen side-b synonyms, averaged over 5 seeds.

```python
from gpt_classifier import (GPT, GPTConfig, GPT_MODES, GPTClassifier, classify, fit_gpt_classifier, gpt_classifier,
                            lengths_from_padding, pretrain_causal_lm, run_gpt_experiment, set_gpt_trainable)

gcfg = GPTConfig(vocab_size=len(vocab), context_length=MAX_LEN, d_model=64, n_heads=4, n_layers=2)
torch.manual_seed(0)
gpt = GPT(gcfg)
lm_losses = pretrain_causal_lm(gpt, pre_ids, vocab.pad, steps=1200)
print(f"next-token loss: first 10 steps {sum(lm_losses[:10]) / 10:.2f}, last 50 steps {sum(lm_losses[-50:]) / 50:.2f}")

# right padding does not change the logits at the last real token
probe = GPTClassifier(gpt, 4, vocab.pad, pool="last").eval()
sent = pre_ids[:1]
lengths = lengths_from_padding(pre_ids[:64], vocab.pad)
print("sentence lengths in the corpus (with [CLS] and [SEP]):", sorted(set(lengths.tolist())), "of", MAX_LEN, "positions")
alone = sent[:, :int(lengths_from_padding(sent, vocab.pad))]               # the same sentence, no padding at all
print("max difference, alone vs padded:", f"{(probe(alone) - probe(sent)).abs().max().item():.1e}")
```

Expected output:

```text
next-token loss: first 10 steps 4.05, last 50 steps 1.61
sentence lengths in the corpus (with [CLS] and [SEP]): [8, 9, 10] of 12 positions
max difference, alone vs padded: 1.3e-07
```

The loss falls from about ln 119 ≈ 4.8 toward the entropy of the sentence generator. Now compare four ways to read the hidden states, all with the last block, the final LayerNorm and the head trainable (`last` mode). Each model is tested twice on the unseen synonyms: on padded batches, as in training, and one sentence at a time with its padding removed, as a deployed `classify` call would see it.

```python
def gpt_average(pretrained, pool, mode, seeds=5, **kw):
    runs = [run_gpt_experiment(pretrained, gcfg, vocab, pool, mode, 16, seed=s, **kw) for s in range(seeds)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}

print(f"{'read from':<28}{'padded batches':>15}{'one at a time':>15}")
pool_rows = {}
for label, pool in [("(a) last real token", "last"), ("(b) first token", "first"), ("(c) mean over real tokens", "mean"),
                    ("(d) index -1 of padded rows", "last_unsafe")]:
    pool_rows[pool] = gpt_average(gpt, pool, "last")
    print(f"{label:<28}{pool_rows[pool]['unseen']:>15.2f}{pool_rows[pool]['alone']:>15.2f}")
```

Expected output:

```text
read from                    padded batches  one at a time
(a) last real token                    0.96           0.96
(b) first token                        0.25           0.25
(c) mean over real tokens              1.00           1.00
(d) index -1 of padded rows            0.87           0.35
```

Read the table in three steps.

1. **(b) is at chance, 0.25.** Position 0 is `[CLS]` and sees only itself, so every sentence gets the same vector, whatever it says.
2. **(a) and (c) work, and are the same in both columns.** (a) reads the one position that has seen everything; because of the causal mask, padding after it cannot change it, so batching does not matter. (c) averages over real tokens, which lets all positions vote; it is strong on this easy task.
3. **(d) is the classic bug, and it hides.** Index −1 of a right-padded row is a pad position. In our corpus every row is padded (the longest sentence has 10 tokens in 12 positions), so during training and in padded test batches the head always reads some pad position, which still attends to the whole sentence and works reasonably (0.87). Served alone, a sentence has no padding, index −1 is now a real token, and the head sees a vector it was never trained on: accuracy falls close to chance. Nothing crashes. A test that compares batched and one-at-a-time predictions catches it.

Next the freezing modes (all read the last real token), with the encoder rows of Step 5 for comparison.

```python
print(f"{'strategy':<24}{'trainable':>10}{'train':>7}{'unseen':>8}")
rows = [("GPT from scratch, all", gpt_average(None, "last", "all"))]
rows += [(f"pretrained GPT, {m}", pool_rows["last"] if m == "last" else gpt_average(gpt, "last", m)) for m in GPT_MODES]
for name, r in rows:
    print(f"{name:<24}{r['trainable']:>10,.0f}{r['train']:>7.2f}{r['unseen']:>8.2f}")
```

Expected output:

```text
strategy                 trainable  train  unseen
GPT from scratch, all      108,356   1.00    0.27
pretrained GPT, head           260   0.97    0.84
pretrained GPT, last        50,180   1.00    0.96
pretrained GPT, all        108,356   1.00    1.00
```

The pattern repeats the encoder's: a GPT trained from scratch on 16 sentences is at chance on the unseen words, the pretrained one transfers, and unfreezing more of it helps. Unlike the encoder, the GPT's frozen features are not enough here (head only is clearly behind), because under the causal mask a single position has to carry the whole sentence; opening the last block, or everything, closes the gap. The pretrained GPT's frozen features are weaker than the encoder's (1.00 in Step 5), a reminder that a decoder pretrained for next-token prediction is not optimised to put a summary of the input in one vector. Finally, a `classify` function wraps what a user needs, and `state_dict` saves and restores the fine-tuned model:

```python
import io

trx, try_, _, _ = make_task(16, 400, vocab, seed=0)
clf = gpt_classifier(gpt, gcfg, 4, vocab.pad, "last")
set_gpt_trainable(clf, "last")
fit_gpt_classifier(clf, trx, try_, epochs=20)
words = "the tune and the gig composes again".split()
print("prediction for", repr(" ".join(words)), "->", classify(clf, vocab, words, MAX_LEN, TOPIC_NAMES))

buffer = io.BytesIO()
torch.save(clf.state_dict(), buffer)
buffer.seek(0)
reloaded = gpt_classifier(None, gcfg, 4, vocab.pad, "last")
reloaded.load_state_dict(torch.load(buffer))
print("reloaded model predicts the same:", classify(reloaded, vocab, words, MAX_LEN, TOPIC_NAMES) == classify(clf, vocab, words, MAX_LEN, TOPIC_NAMES))
```

Expected output:

```text
prediction for 'the tune and the gig composes again' -> music
reloaded model predicts the same: True
```

(`classify` encodes the words with `[CLS]` and `[SEP]`, truncates to the context length, pads on the right, gathers the last real token and returns the label name.)

## Use it

A linear probe is logistic regression on fixed features, and scikit-learn has a tuned solver for exactly that. We extract the mean-pooled features once, fit `LogisticRegression`, and compare with our gradient-trained head:

```python
from sklearn.linear_model import LogisticRegression

ftrain = extract_features(pretrained, train_x, "mean")
funseen = extract_features(pretrained, unseen_x, "mean")
skl = LogisticRegression(C=100.0, max_iter=2000).fit(ftrain.numpy(), train_y.numpy())

ours = clone_classifier(pretrained, cfg, 4, "mean")
set_trainable(ours, "head")
fit(ours, train_x, train_y, epochs=20)
ours.eval()
with torch.no_grad():
    ours_pred = ours.head(funseen).argmax(-1).numpy()
print("sklearn unseen accuracy:", round(float((skl.predict(funseen.numpy()) == unseen_y.numpy()).mean()), 3))
print("ours    unseen accuracy:", round(float((ours_pred == unseen_y.numpy()).mean()), 3))
print("predictions agree on", round(float((skl.predict(funseen.numpy()) == ours_pred).mean()), 3), "of the unseen sentences")
```

```text
sklearn unseen accuracy: 1.0
ours    unseen accuracy: 1.0
predictions agree on 1.0 of the unseen sentences
```

Caching features is also how frozen-encoder pipelines are run in practice: one forward pass per example, then any classical learner ([Part 6](../../06-classical-ml/README.md)) on top, with no GPU needed for training.

With real pretrained checkpoints you would use Hugging Face `transformers`. The model, the head and the freezing are the same as above (optional, downloads a model, so it does not run in the book):

```python
# no-run
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

name = "bert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=4)  # new head on [CLS]

for p in model.base_model.parameters():      # frozen features: train only the head
    p.requires_grad = False

args = TrainingArguments(output_dir="out", learning_rate=1e-3, num_train_epochs=3,
                         per_device_train_batch_size=16, weight_decay=0.01)
# Trainer(model=model, args=args, train_dataset=..., eval_dataset=...).train()
```

For ready-made classifiers the quickest route is a `pipeline`, which bundles the tokenizer, the model and the label names. It is not run here (it downloads weights):

```python
# no-run
from transformers import pipeline

classify = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
print(classify(["The food was wonderful.", "The service was slow and rude."]))
# [{'label': 'POSITIVE', 'score': 0.99...}, {'label': 'NEGATIVE', 'score': 0.99...}]
```

For real checkpoints, continued pretraining and whole-word masking are one line each in Hugging Face `transformers` (optional, downloads a model, so it does not run in the book):

```python
# no-run
from transformers import (AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          DataCollatorForWholeWordMask, Trainer, TrainingArguments)

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForMaskedLM.from_pretrained("bert-base-uncased")
# token masking: 15% of tokens
collator = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=0.15)
# whole-word masking: groups "##" pieces of one word and masks them together
collator = DataCollatorForWholeWordMask(tok, mlm_probability=0.15)
# Trainer(model=model, args=TrainingArguments("domain-bert", learning_rate=5e-5, num_train_epochs=1),
#         train_dataset=tokenized_domain_text, data_collator=collator).train()
# Then fine-tune the saved model on the small labelled set exactly as above.
```

And SetFit for few-shot classification (optional, downloads a model):

```python
# no-run
from datasets import Dataset            # pip install setfit datasets
from setfit import SetFitModel, SetFitTrainer

train = Dataset.from_dict({"text": ["great food", "awful service", "lovely staff", "cold soup"], "label": [1, 0, 1, 0]})
model = SetFitModel.from_pretrained("sentence-transformers/paraphrase-mpnet-base-v2")
trainer = SetFitTrainer(model=model, train_dataset=train, num_iterations=20)   # pairs generated per example
trainer.train()
print(model.predict(["the soup was wonderful"]))
```

Choosing the checkpoint is part of the work. Read its **model card**: which data it was fine-tuned on (here the SST-2 movie-review sentences, so expect trouble with other domains), which label scheme and language it uses, its licence, the reported accuracy and on which test set, and any listed limitations or bias evaluations. Check that the tokenizer is the one the model was trained with (`AutoTokenizer` for the same name does that), and run the Step 8 probe and a handful of your own examples before trusting the scores: a pipeline returns a confident number for any input, including text far from its training data.

A head on frozen features can take a large rate such as the 10⁻³ above (our toy's head used 10⁻²). For full fine-tuning, leave the freezing loop out and set `learning_rate=2e-5`: Hugging Face applies one rate to the head and the encoder, and 2·10⁻⁵ is a typical value for a 110-million-parameter encoder, about 50 times smaller than 10⁻³, the largest encoder rate that was safe on our toy in step 6.

## Common mistakes

- **Using a "from scratch" learning rate on a pretrained encoder.** Rates that work for training a network from random initialisation (10⁻³ to 10⁻²) can wipe out pretraining. Start small, watch the drift or the validation loss, and raise only if training stalls.
- **Measuring on the same words you trained on.** If the test set shares vocabulary, topics or near-duplicates with the training set, a model from scratch looks nearly as good as a pretrained one (here 0.8 versus 1.0 on seen words). Build a test that matches how the model will be used: new phrasing, new products, later dates.
- **"Freezing" by zeroing gradients instead of setting `requires_grad = False`.** If the frozen weights stay in the optimizer with zero gradients, AdamW's decoupled weight decay still shrinks them. `fit` builds the optimizer from trainable parameters only, and step 4 checks that the frozen encoder is bit-identical afterwards.
- **Forgetting `model.eval()` when extracting features.** Dropout stays on and the features become random. `extract_features` and `accuracy` switch it for you.
- **Judging with accuracy on imbalanced classes.** A head that always predicts the majority class scores well. Report precision, recall and F1 per class ([6.6](../../06-classical-ml/06-evaluation-metrics/README.md)).
- **Running many epochs on a tiny label set and trusting the training loss.** With 16 sentences the training accuracy hits 1.0 for every method, including the one that fails on unseen words. Only held-out data tells them apart.

## Summary

- A classification head is pooling (`[CLS]` vector or mean of token vectors), dropout and one linear layer; for K classes and width d it adds K·d + K parameters.
- Three ways to use a pretrained encoder: frozen features (head only), partial unfreezing (head plus top blocks), full fine-tuning. Freezing is `requires_grad = False` plus an optimizer built from the trainable parameters.
- Pretraining is the source of generalisation: on our task a from-scratch encoder is at chance on words it never saw labelled, every pretrained variant is not.
- Fine-tuning learning rates must be small. Measured by relative weight drift ‖θ − θ₀‖ / ‖θ₀‖: a large rate rewrites the encoder and unseen-word accuracy collapses while training accuracy stays perfect.
- Mean pooling gives better frozen features than an untuned `[CLS]` vector; after fine-tuning, `[CLS]` works because the task has taught it.
- Discriminative learning rates and gradual unfreezing (Howard and Ruder 2018) protect the lower layers.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Howard, J., Ruder, S. (2018). Universal language model fine-tuning for text classification. *ACL 2018*. https://doi.org/10.18653/v1/P18-1031
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: pre-training of deep bidirectional Transformers for language understanding. *NAACL-HLT 2019*. https://doi.org/10.18653/v1/N19-1423
- Peters, M. E., Ruder, S., Smith, N. A. (2019). To tune or not to tune? Adapting pretrained representations to diverse tasks. *Proceedings of the 4th Workshop on Representation Learning for NLP*. https://doi.org/10.18653/v1/W19-4302
- Liu, Y., et al. (2019). RoBERTa: a robustly optimized BERT pretraining approach. https://arxiv.org/abs/1907.11692
- Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization (AdamW). *ICLR 2019*. https://arxiv.org/abs/1711.05101
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 15, "Transformers for Natural Language Processing and Chatbots" (pipelines, fine-tuning).
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\* 2019*. https://arxiv.org/abs/1810.03993
- Kiritchenko, S., Mohammad, S. (2018). Examining gender and race bias in two hundred sentiment analysis systems. *Proceedings of *SEM 2018*. https://arxiv.org/abs/1805.04508
- Tunstall, L. et al. (2022). Efficient few-shot learning without prompts (SetFit). https://arxiv.org/abs/2209.11055
- Gururangan, S. et al. (2020). Don't stop pretraining: adapt language models to domains and tasks. *ACL 2020*. https://doi.org/10.18653/v1/2020.acl-main.740
- Sun, Y. et al. (2019). ERNIE: enhanced representation through knowledge integration. https://arxiv.org/abs/1904.09223
- Cui, Y. et al. (2021). Pre-training with whole word masking for Chinese BERT. *IEEE/ACM TASLP* 29. https://doi.org/10.1109/TASLP.2021.3124365
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapters 4 and 11 (few-shot classification with SetFit, continued pretraining and whole-word masking).
- Radford, A., Narasimhan, K., Salimans, T., Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI technical report. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Chapter 6 (fine-tuning a GPT for classification: reading the last token, padding, which layers to train) and Appendix E (LoRA on the classifier).
