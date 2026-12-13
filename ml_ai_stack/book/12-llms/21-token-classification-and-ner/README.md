# 12.21 Token classification and named-entity recognition

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.3 Encoder models: BERT](../03-encoder-models-bert/README.md), [12.4 Fine-tuning encoders for classification](../04-fine-tuning-encoders/README.md), [7.6 Hidden Markov models](../../07-statistical-learning-theory/06-hidden-markov-models/README.md)
>
> You will be able to: turn entity spans into BIO tags and back, align word labels with subword tokens, score a tagger by entity-level F1 and say why token accuracy misleads, fine-tune an encoder with a per-token head, and remove invalid tag sequences with a constrained Viterbi decode.

**Origin.** Recognising names of people, organisations and places in text was a shared task at MUC-6 in 1995; the CoNLL-2003 shared task ([Tjong Kim Sang and De Meulder 2003](#references)) fixed the four types PER, ORG, LOC and MISC and the exact-match F1 score still reported today. Taggers were built on hidden Markov models and conditional random fields, with a Viterbi decode over tag sequences. [Devlin et al. (2019)](#references) showed that a pretrained encoder with one linear layer per token reached the best results on CoNLL-2003 by fine-tuning, and that recipe is the standard starting point.

## Why this matters

Sequence classification gives one label per text ([12.4](../04-fine-tuning-encoders/README.md)). Many practical tasks need a label per *piece* of text: which words in a contract are party names, which phrases in a ticket are product names, which spans of a document are personal data that must be removed before it is shared ([guardrails, 13.12](../../13-llm-and-agent-engineering/12-guardrails/README.md), covers redaction in LLM pipelines). The change from sequence labels to token labels is small in the model and large in the details: subword tokens no longer line up with words, the labels form spans, the metric is about spans, and the tags have grammar. Those details are where tagging systems go wrong ([Alammar and Grootendorst 2024](#references), chapter 11).

## Intuition

Read the sentence `marden works at telska labs in port vorden .` Without knowing any of these names you can tell that the first is a person (it is the subject of `works at`), the second an organisation (`labs` follows it), and the third a place (`in`). Context decides the type of a name you have never seen. A pretrained encoder produces a context-aware vector for each token; a linear layer over those vectors picks the tag. Fine-tuning lets the encoder adjust those vectors to separate the types.

Two practical problems appear at once. A rare name may be split into several subword pieces, so the model sees more tokens than there are words and each piece needs a label (or none). And the tags of neighbouring tokens are not independent: `I-PER` right after `O` makes no sense. The model's per-token decisions can produce such sequences; a decoder that knows the grammar can forbid them.

## The idea, precisely

**BIO (IOB2) tags.** Each word gets `B-TYPE` if it begins an entity of that type, `I-TYPE` if it continues one, and `O` otherwise. Two adjacent entities of one type are told apart by the `B-`. With four types there are 9 tags. Converting spans to tags and back is lossless for valid sequences.

**Subword alignment.** A word may split into pieces (`marden` becomes `mar` and `##den`). Let the word have tag `B-PER`. The first piece gets `B-PER`; later pieces get `I-PER` (or are ignored with the label -100, a convention that makes the loss skip them). `[CLS]`, `[SEP]` and padding always get -100. At prediction time the word's tag is read from its first piece.

**Loss.** For token positions t with label yₜ ≠ -100 the loss is the mean of -log softmax(W hₜ)[yₜ], a cross-entropy that skips ignored positions; `ignore_index=-100` in PyTorch.

**Entity-level F1.** A predicted entity counts as correct only if its start, its end and its type all equal those of a gold entity. With TP exact matches, P predicted and G gold entities: precision = TP/P, recall = TP/G, F1 = 2PR/(P+R). *Token accuracy* counts correct tags over all positions. Because many tokens are `O` (in typical text, most), a model that predicts `O` everywhere gets a high token accuracy and an F1 of zero.

**Constrained decoding.** Let the model give log-probabilities ℓₜ(k) for tag k at position t. Taking the argmax at each position can produce sequences such as `O I-PER`. Define an allowed-transition matrix A, with A[i, j] true unless tag j is `I-X` and tag i is neither `B-X` nor `I-X`, and forbid a sequence starting with `I-`. The best allowed sequence maximises Σₜ ℓₜ(yₜ) subject to A[yₜ₋₁, yₜ], found by the Viterbi dynamic programme in O(T·K²), exactly as in [7.6](../../07-statistical-learning-theory/06-hidden-markov-models/README.md) with the transition scores set to 0 or -∞.

## Build it

The code is in [`src/ner_toolkit.py`](src/ner_toolkit.py). The toy language has function words and invented names. A name is one or two word pieces (WordPiece style: `mar` + `##den`). The same pool of names can be a person, an organisation (name plus `labs`, `group` or `bank`) or a location (optionally after `new` or `port`), so the type of an unseen name must come from its context.

### Step 1: spans, tags and subword alignment

```python
from ner_toolkit import (NAMES, TAGS, NerVocab, align_labels, bio_to_spans, make_ner_data, pieces, spans_to_bio)

vocab = NerVocab()
words, spans = make_ner_data(1, NAMES, seed=3)[0]
tags = spans_to_bio(len(words), spans)
ids, word_of = vocab.encode_words(words)
labels = align_labels(tags, word_of)
n_tokens = sum(1 for w in word_of if w >= 0) + 2
print("words :", " ".join(words))
print("spans :", spans)
print("tags  :", " ".join(tags))
print("tokens:", " ".join(vocab.itos[i] for i in ids[:n_tokens]))
print("labels:", " ".join("-100" if l == -100 else TAGS[l] for l in labels[:n_tokens]))
print("round trip spans -> tags -> spans:", bio_to_spans(tags) == spans)
```

```text
words : oxa pelden lives in zebska with mar vorden .
spans : [(0, 1, 'PER'), (4, 4, 'LOC'), (6, 7, 'PER')]
tags  : B-PER I-PER O O B-LOC O B-PER I-PER O
tokens: [CLS] oxa pel ##den lives in zeb ##ska with mar vor ##den . [SEP]
labels: -100 B-PER I-PER I-PER O O B-LOC I-LOC O B-PER I-PER I-PER O -100
round trip spans -> tags -> spans: True
```

Special tokens carry -100, the first piece of a name carries the word's tag, and a later piece carries the matching `I-` tag.

### Step 2: the metrics, and why accuracy misleads

`entity_f1` counts exact span matches. In the example below the model gets one of three entities exactly right, mislabels the type of the second and cuts the third one word short; token accuracy still looks fine.

```python
from ner_toolkit import entity_f1, token_accuracy

gold = [[(0, 1, "PER"), (4, 4, "LOC"), (6, 8, "ORG")]]
pred = [[(0, 1, "PER"), (4, 4, "ORG"), (6, 7, "ORG")]]
gold_tags = [spans_to_bio(10, gold[0])]
pred_tags = [spans_to_bio(10, pred[0])]
print("entity metrics:", {k: round(v, 3) for k, v in entity_f1(gold, pred).items()})
print("token accuracy:", round(token_accuracy(gold_tags, pred_tags), 3))
all_o = [["O"] * 10]
print("predict O everywhere: token accuracy", round(token_accuracy(gold_tags, all_o), 3), " entity F1", entity_f1(gold, [[]])["f1"])
```

```text
entity metrics: {'precision': 0.333, 'recall': 0.333, 'f1': 0.333}
token accuracy: 0.8
predict O everywhere: token accuracy 0.4  entity F1 0.0
```

The counts are hand-checkable: TP = 1, predicted = 3, gold = 3, so P = R = 1/3 and F1 = 1/3; and 8 of 10 tags match. Exact matching is strict by design: a span with the right words and the wrong type, or the right type and one word too few, earns nothing.

### Step 3: pretrain, then freeze or fine-tune

We pretrain the 12.3 encoder with masked-language modelling on 4,000 *unlabelled* sentences that use all 70 names. The labelled training set has only 300 sentences built from 35 of the names; the test set has 300 sentences built from the other 35, names the tagger has never seen with a label. The *frozen* variant trains only the linear head; the *fine-tuned* one updates everything.

```python
import copy
import random
import torch
from ner_toolkit import (BertConfig, MaskedLM, TokenClassifier, count_invalid_transitions, encode_ner, predict_word_tags,
                         train_mlm, train_token_classifier)

torch.set_num_threads(1)
rng = random.Random(0)
shuffled = NAMES[:]
rng.shuffle(shuffled)
train_names, test_names = shuffled[:35], shuffled[35:]
cfg = BertConfig(vocab_size=len(vocab), max_len=24, d_model=64, n_heads=4, n_layers=2)

unlabelled_X, _, _ = encode_ner(make_ner_data(4000, NAMES, seed=5), vocab)
torch.manual_seed(0)
mlm = MaskedLM(cfg)
train_mlm(mlm, unlabelled_X, vocab.mask, [0, 1, 2, 3, 4], steps=800, batch=64, lr=2e-3)

train_data, test_data = make_ner_data(300, train_names, seed=1), make_ner_data(300, test_names, seed=2)
X, Y, _ = encode_ner(train_data, vocab)
Xt, _, Wt = encode_ner(test_data, vocab)
gold_spans = [s for _, s in test_data]
gold_tags = [spans_to_bio(len(w), s) for w, s in test_data]
print("share of O tags in the test set:", round(sum(t == "O" for g in gold_tags for t in g) / sum(len(g) for g in gold_tags), 3))

models = {}
for name, freeze, steps in [("frozen encoder", True, 200), ("fine-tuned", False, 150)]:
    model = TokenClassifier(copy.deepcopy(mlm.encoder), freeze_encoder=freeze)
    losses = train_token_classifier(model, X, Y, steps=steps)
    models[name] = model
    pred = predict_word_tags(model, Xt, Wt)
    f = entity_f1(gold_spans, [bio_to_spans(t) for t in pred])
    print(f"{name:15s} loss {losses[-1]:.3f}   token acc {token_accuracy(gold_tags, pred):.3f}   "
          f"entity P {f['precision']:.3f} R {f['recall']:.3f} F1 {f['f1']:.3f}   invalid transitions {sum(count_invalid_transitions(t) for t in pred)}")
```

```text
share of O tags in the test set: 0.509
frozen encoder  loss 0.768   token acc 0.813   entity P 0.395 R 0.533 F1 0.454   invalid transitions 258
fine-tuned      loss 0.006   token acc 0.996   entity P 0.982 R 0.991 F1 0.987   invalid transitions 8
```

### Step 4: constrained decoding

We decode the same models with Viterbi under the IOB2 transition mask. The per-token probabilities are unchanged; only the choice of sequence differs.

```python
for name, model in models.items():
    for constrained in [False, True]:
        pred = predict_word_tags(model, Xt, Wt, constrained=constrained)
        f = entity_f1(gold_spans, [bio_to_spans(t) for t in pred])
        bad = sum(count_invalid_transitions(t) for t in pred)
        print(f"{name:15s} {'Viterbi ' if constrained else 'argmax  '} F1 {f['f1']:.3f}   invalid transitions {bad}")
```

```text
frozen encoder  argmax   F1 0.454   invalid transitions 258
frozen encoder  Viterbi  F1 0.615   invalid transitions 0
fine-tuned      argmax   F1 0.987   invalid transitions 8
fine-tuned      Viterbi  F1 0.989   invalid transitions 0
```

## Use it

With the Hugging Face stack the same pipeline is a few lines. The calls download a model and a dataset, so they do not run in the book:

```python
# no-run
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments, pipeline)

labels = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
tok = AutoTokenizer.from_pretrained("bert-base-cased")
model = AutoModelForTokenClassification.from_pretrained("bert-base-cased", num_labels=len(labels))

def tokenize_and_align(batch):
    enc = tok(batch["tokens"], is_split_into_words=True, truncation=True)
    enc["labels"] = []
    for i, tags in enumerate(batch["ner_tags"]):
        prev, row = None, []
        for w in enc.word_ids(i):                              # None for special tokens
            row.append(-100 if w is None or w == prev else tags[w])   # label only the first piece
            prev = w
        enc["labels"].append(row)
    return enc

trainer = Trainer(model=model, args=TrainingArguments("ner", num_train_epochs=3),
                  train_dataset=tokenized_train, data_collator=DataCollatorForTokenClassification(tok))
trainer.train()

ner = pipeline("ner", model=model, tokenizer=tok, aggregation_strategy="simple")   # merges pieces and B-/I- into spans
print(ner("Maria works at Acme Labs in Lisbon."))
```

The `word_ids` call is the library's version of our `word_of`, and `aggregation_strategy="simple"` is `bio_to_spans` with scores. The `seqeval` package computes the entity F1 of Step 2. Two practical notes. A model that finds personal data is a first step in de-identification (removing names before text is stored or sent to a model), but a tagger misses some entities, so redaction pipelines combine it with pattern rules and review. And the `-100` convention for later pieces is a choice: labelling all pieces (our default) or only the first gives similar results, and what matters is to read predictions the way you trained.

## Common mistakes

- **Reporting token accuracy.** Many tokens are `O` (about half in our toy, and more in typical text); accuracy hides errors on entities (Step 2). Report entity-level precision, recall and F1.
- **Misaligned labels.** Words and subword tokens have different lengths. Build the labels from the word index of each token and check that special tokens carry -100, as in Step 1.
- **Training and reading on different conventions.** If only the first piece was labelled in training, read the first piece's prediction; otherwise you read a position the model never learned.
- **Leaking names between train and test.** If the same names occur in both sets, you measure memorisation. Hold out names (as here) to test whether the model uses context.
- **Ignoring invalid tag sequences.** Argmax decoding can emit `I-X` after `O`; depending on the span reader, that becomes a spurious entity or is dropped. Decode with the transition mask or at least count the violations.
- **Cross-entropy without `ignore_index`.** Computing the loss on -100 labels is an error in PyTorch, and padding it as `O` teaches the model to predict `O` on padding.

## Summary

- Token classification puts a linear layer on every token vector and trains with cross-entropy that skips -100 labels.
- BIO tags encode spans; converting back must be lossless for valid sequences. Subword alignment gives the first piece the word's tag and later pieces the `I-` tag or -100, and special tokens always -100.
- Entity-level F1 counts exact span-and-type matches. Token accuracy is inflated by the `O` tag.
- On the toy, a frozen pretrained encoder with a linear head reached an entity F1 of only 0.45 on names it had never seen with a label, and fine-tuning raised it to 0.99; the frozen model's argmax output contained hundreds of invalid transitions.
- A Viterbi decode with a transition mask removes invalid sequences and, here, raised F1 for both models.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Tjong Kim Sang, E. F., De Meulder, F. (2003). Introduction to the CoNLL-2003 shared task: language-independent named entity recognition. *CoNLL 2003*. https://aclanthology.org/W03-0419/
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: pre-training of deep bidirectional transformers for language understanding. *NAACL 2019*. https://arxiv.org/abs/1810.04805
- Ramshaw, L., Marcus, M. (1995). Text chunking using transformation-based learning. *Third Workshop on Very Large Corpora*. (IOB tags)
- Lafferty, J., McCallum, A., Pereira, F. (2001). Conditional random fields: probabilistic models for segmenting and labeling sequence data. *ICML 2001*.
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 11, "Fine-tuning representation models" (named-entity recognition).
