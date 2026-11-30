# 12.4 Fine-tuning encoders for classification

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.3 Encoder models: BERT](../03-encoder-models-bert/README.md), [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md), [6.6 Metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: put a classification head on a pretrained encoder, choose between frozen features, partial unfreezing and full fine-tuning, count what each one trains, and explain with measurements why a large learning rate destroys pretrained knowledge.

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
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapters 4 and 11.
