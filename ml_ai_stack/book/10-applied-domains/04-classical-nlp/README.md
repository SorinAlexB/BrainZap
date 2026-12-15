# 10.4 Classical NLP: n-grams, TF-IDF

> Track: **Deep** · Time: ~80 min · Prerequisites: [6.9 Naive Bayes](../../06-classical-ml/09-naive-bayes/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md)
>
> You will be able to: turn raw text into token, n-gram and TF-IDF vectors that match scikit-learn number for number, rank documents by cosine similarity, train and inspect a multinomial naive Bayes text classifier, and explain where bag-of-words methods break.

**Origin.** Weighting a search term by how *rare* it is across a collection, the inverse document frequency, was proposed by Karen Spärck Jones in 1972 ([Spärck Jones 1972](#references)). Gerard Salton's SMART group made documents into term-weight vectors compared by cosine, and [Salton and Buckley (1988)](#references) compared the TF-IDF weighting schemes that search engines then used for decades. Classifying documents with Bayes' rule over their words goes back to [Maron (1961)](#references); the multinomial "bag of words" form used here was set out and compared with the alternatives by [McCallum and Nigam (1998)](#references).

## Why this matters

Before you fine-tune a language model on a text problem, you should know what a ten-line TF-IDF model scores. It trains in milliseconds, needs no GPU, and every weight can be read. On many topic and spam problems it is hard to beat by much; when an expensive model beats it by only two points, that is worth knowing before you ship the expensive one. TF-IDF's close relative BM25 is still the lexical half of most "hybrid" retrieval systems that feed LLMs ([13.5](../../13-llm-and-agent-engineering/05-advanced-rag/README.md)). And the ways bag-of-words fails (it ignores word order, and it knows nothing about a word it has not seen) are exactly what word embeddings ([10.5](../05-word-embeddings/README.md)) and Transformers were built to fix.

## Intuition

A computer cannot divide a sentence by two. To use text in a model we have to turn every document into a vector of fixed length. The classical recipe has four steps:

```mermaid
flowchart LR
    A["raw text"] --> B["tokens: lowercase words"]
    B --> C["terms: words and n-grams"]
    C --> D["counts per document"]
    D --> E["weights: TF-IDF, unit length"]
    E --> F["classifier or search by cosine"]
```

Take three documents: "the cat sat", "the cat ran", "the dog ran fast". The vocabulary is every term seen, in alphabetical order: cat, dog, fast, ran, sat, the. Each document becomes a row of counts:

| | cat | dog | fast | ran | sat | the |
| --- | --- | --- | --- | --- | --- | --- |
| the cat sat | 1 | 0 | 0 | 0 | 1 | 1 |
| the cat ran | 1 | 0 | 0 | 1 | 0 | 1 |
| the dog ran fast | 0 | 1 | 1 | 1 | 0 | 1 |

This is a **bag of words**: the order of the words is gone, only how often each occurs is kept. "dog bites man" and "man bites dog" get the same row.

Raw counts give "the" as much weight as "cat", although "the" appears in every document and so tells us nothing about which document we are looking at. TF-IDF multiplies each count by a weight that is large for rare terms and small for common ones, then scales each row to length 1, so a long review does not look more similar to everything just because it has more words.

To keep a little word order, add **n-grams**: runs of n consecutive tokens. The bigrams of "not good at all" are "not good", "good at", "at all". A unigram model sees "not" and "good" separately; a bigram model sees "not good" as one feature.

## The idea, precisely

**Tokens.** We follow scikit-learn's defaults so the numbers can be compared: lowercase the text, then keep every run of two or more *word characters* (letters, digits, underscore), the regular expression `\b\w\w+\b`. Punctuation disappears, and so do one-letter words such as "I" and "a".

**Count matrix.** For n documents and a vocabulary of V terms, X is the n × V matrix with X[i, t] = number of times term t occurs in document i. It is almost all zeros: a review uses perhaps 10 of the thousands of terms in the vocabulary, which is why libraries store it as a *sparse* matrix.

**Document frequency and IDF.** df(t) is the number of documents that contain t at least once. scikit-learn's default smoothed IDF is

```text
idf(t) = ln( (1 + n) / (1 + df(t)) ) + 1
```

The 1s inside the logarithm act as if one extra document contained every term once, which keeps the ratio finite; the + 1 outside means a term that occurs in every document gets weight 1 instead of 0. Textbooks often write the unsmoothed idf(t) = log(n / df(t)), which gives such a term weight 0. Both rank rare terms above common ones; they give different numbers, so state which one you use.

**TF-IDF and normalisation.** The weight of term t in document i is tf(i, t) · idf(t), where tf is the raw count (or 1 + ln count with "sublinear" tf, which stops a word repeated ten times from counting ten times as much). Each row is then divided by its Euclidean length:

```text
w[i, t] = X[i, t] · idf(t)          v_i = w_i / ||w_i||₂
```

**Cosine similarity.** For unit-length rows the cosine of the angle between two documents is just the dot product, cos(i, j) = v_iᵀ v_j, a number between 0 (no shared terms, since all weights are non-negative) and 1 (the same direction). Searching a collection means computing this for the query against every document and sorting.

**Worked example.** In the three documents above, n = 3. "the" has df = 3, so idf = ln(4/4) + 1 = 1. "cat" and "ran" have df = 2: idf = ln(4/3) + 1 = 1.2877. "sat", "dog" and "fast" have df = 1: idf = ln(4/2) + 1 = 1.6931. The first document "the cat sat" gets weights (cat 1.2877, sat 1.6931, the 1) with length √(1.2877² + 1.6931² + 1²) = 2.3505, so after normalising: cat 0.5478, sat 0.7203, the 0.4254. The common word now has the smallest weight.

**Multinomial naive Bayes.** To classify a document d into a class c (positive or negative review), Bayes' rule gives P(c | d) ∝ P(c) P(d | c). The multinomial model treats the document as a sequence of independent draws of terms from a class-specific distribution θ_c over the vocabulary. With x_t the count of term t in d,

```text
log P(c | d) = log P(c) + Σ_t x_t · log θ_c,t + constant
θ_c,t = (N_c,t + α) / (N_c + α·V)
```

where N_c,t is how often term t occurs in the training documents of class c, N_c = Σ_t N_c,t, V the vocabulary size and α > 0 the additive (Laplace when α = 1) smoothing. Without smoothing, one test word never seen in class c gives θ_c,t = 0 and log P(c | d) = −∞, whatever the other words say. The "naive" independence assumption is badly wrong for language ("New" and "York" are not independent), yet the arg max over classes is often right, because the classifier only needs the right class to score highest, not calibrated probabilities ([6.9](../../06-classical-ml/09-naive-bayes/README.md) has the general theory).

Read the formula as a linear model: log P(c | d) is a dot product of the count vector with the weights log θ_c, plus a bias log P(c). For two classes the decision depends only on the differences log θ_pos,t − log θ_neg,t, one number per term, and those numbers are the model's explanation of itself.

## Build it

The code lives in [`src/tfidf_nb.py`](src/tfidf_nb.py). Our data is [`data/reviews.tsv`](data/reviews.tsv): 160 short product reviews written for this book, in 80 pairs about the same product, one positive and one negative. Because each pair shares its topic words ("battery", "screen"), a classifier has to learn sentiment words, not product names.

### Step 1: tokens and n-grams

```python
import numpy as np
from tfidf_nb import (MultinomialNaiveBayes, bigram_lm_prob, build_vocabulary, cosine_similarity_rows,
                      count_matrix, inverse_document_frequency, load_reviews, ngrams, tfidf_transform,
                      tokenize, top_terms)

tokens = tokenize("Not good at all; I'd say 2/10.")
print(tokens)
print(ngrams(tokens, 1, 2))
```

Expected output:

```text
['not', 'good', 'at', 'all', 'say', '10']
['not', 'good', 'at', 'all', 'say', '10', 'not good', 'good at', 'at all', 'all say', 'say 10']
```

Note what the tokenizer threw away: "I'd" entirely ("I" and "d" are single characters), the semicolon, and the "2" of "2/10", leaving a meaningless "10". For sentiment the lost rating matters. Tokenization is a modelling decision, not a detail; [12.2](../../12-llms/02-tokenization/README.md) shows the subword tokenizers that LLMs use instead.

**Stemming and lemmatization.** Classical pipelines often merge word forms before counting, so "returns", "returned" and "returning" share one column. A *stemmer* chops suffixes by rules (Porter's 1980 algorithm is the classic); it is fast but produces non-words and misses irregular forms. A *lemmatizer* maps each word to its dictionary form (its lemma) using a vocabulary and, ideally, the part of speech, so "was" becomes "be" and "better" becomes "good". A toy version of each shows the difference:

```python
def crude_stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word

LEMMAS = {"was": "be", "were": "be", "is": "be", "better": "good", "returned": "return",
          "returning": "return", "returns": "return", "batteries": "battery", "mice": "mouse"}
words = ["returned", "returning", "returns", "batteries", "was", "better", "mice"]
print([crude_stem(w) for w in words])
print([LEMMAS.get(w, w) for w in words])
```

Expected output:

```text
['return', 'return', 'return', 'batteri', 'was', 'better', 'mice']
['return', 'return', 'return', 'battery', 'be', 'good', 'mouse']
```

In practice use NLTK's `PorterStemmer` or spaCy's lemmatizer (`token.lemma_`). Both shrink the vocabulary and help small datasets; with enough data, or with subword tokenizers and embeddings, they matter much less, and they can hurt when the form carries meaning ("will" the noun and "will" the verb).

### Step 2: vocabulary, counts and TF-IDF on the worked example

```python
docs = ["the cat sat", "the cat ran", "the dog ran fast"]
vocab = build_vocabulary(docs)
counts = count_matrix(docs, vocab)
idf = inverse_document_frequency(counts)
tfidf = tfidf_transform(counts, idf)
print(list(vocab))
print(counts)
print("idf  ", idf.round(4))
print("doc 0", tfidf[0].round(4))
print("cosine similarities:\n", cosine_similarity_rows(tfidf, tfidf).round(3))
```

Expected output:

```text
['cat', 'dog', 'fast', 'ran', 'sat', 'the']
[[1 0 0 0 1 1]
 [1 0 0 1 0 1]
 [0 1 1 1 0 1]]
idf   [1.2877 1.6931 1.6931 1.2877 1.6931 1.    ]
doc 0 [0.5478 0.     0.     0.     0.7203 0.4254]
cosine similarities:
 [[1.    0.544 0.147]
 [0.544 1.    0.442]
 [0.147 0.442 1.   ]]
```

The numbers are the ones computed by hand above. "the cat sat" and "the cat ran" share two terms and get cosine 0.544; "the cat sat" and "the dog ran fast" share only "the", which has the smallest weight, so their cosine is 0.147.

### Step 3: search the reviews

The training half of the reviews is our document collection. A query is vectorised with the collection's vocabulary and IDF; terms the collection has never seen are dropped.

```python
train_x, train_y, test_x, test_y = load_reviews()
print(len(train_x), "training reviews,", len(test_x), "test reviews")

vocab = build_vocabulary(train_x)
counts = count_matrix(train_x, vocab)
idf = inverse_document_frequency(counts)
docs_tfidf = tfidf_transform(counts, idf)
print("vocabulary size:", len(vocab))

query = "the battery dies too fast"
q = tfidf_transform(count_matrix([query], vocab), idf)
scores = cosine_similarity_rows(q, docs_tfidf)[0]
for i in np.argsort(-scores, kind="stable")[:4]:
    print(f"{scores[i]:.3f}  {train_x[i]}")
```

Expected output:

```text
120 training reviews, 40 test reviews
vocabulary size: 400
0.735  The drill is weak and the battery dies fast.
0.250  The hard drive is fast and silent.
0.239  The printer is fast and the prints look sharp.
0.227  Fast delivery and the case fits perfectly.
```

The best match shares "battery", "dies" and "fast"; the next three share only "fast" and "the". This is lexical search: "the charge runs out quickly" means the same as the top review but shares only "the" with it, so it would barely match. Dense embeddings ([13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)) fix exactly that.

### Step 4: a naive Bayes sentiment classifier

Naive Bayes is defined for counts, so we train it on the count matrix.

```python
train_y_arr, test_y_arr = np.array(train_y), np.array(test_y)
test_counts = count_matrix(test_x, vocab)
nb = MultinomialNaiveBayes(alpha=1.0).fit(counts, train_y)
pred = nb.predict(test_counts)
print("test accuracy:", (pred == test_y_arr).mean())
for c, words in top_terms(nb, vocab, k=8).items():
    print(c, words)
```

Expected output:

```text
test accuracy: 0.75
neg ['after', 'weak', 'an', 'awful', 'badly', 'broke', 'died', 'disappointing']
pos ['great', 'easy', 'sharp', 'lasts', 'good', 'excellent', 'comfortable', 'clear']
```

The most telling terms are what you would hope ("great", "excellent", "broke", "awful"), plus a few accidents of a small dataset: "after" and "an" lean negative because negative reviews in this collection often say "after a week" or "within an hour". A model trained on 120 sentences learns its data's quirks along with the signal.

Which reviews does it get wrong?

```python
proba = nb.predict_proba(test_counts)
for text, p, y in zip(test_x, proba, test_y):
    guess = nb.classes_[p.argmax()]
    if guess != y:
        unseen = [t for t in tokenize(text) if t not in vocab]
        print(f"{y} -> {guess} (p={p.max():.2f})  {text}\n      unseen words: {unseen}")
```

Expected output:

```text
neg -> pos (p=0.68)  Not good at all, it stopped working after a week.
      unseen words: ['stopped', 'working']
neg -> pos (p=0.51)  Cheap plastic that feels like it will break soon.
      unseen words: ['will', 'break', 'soon']
neg -> pos (p=0.71)  The speaker crackles at high volume, really annoying.
      unseen words: ['speaker', 'crackles', 'high', 'volume', 'annoying']
pos -> neg (p=0.61)  Highly recommended, it does exactly what it promises.
      unseen words: ['highly', 'recommended', 'exactly', 'what', 'promises']
neg -> pos (p=0.53)  The software update made it slower and buggy.
      unseen words: ['software', 'update', 'made', 'slower', 'buggy']
neg -> pos (p=0.86)  Would not connect at all, even with the drivers.
      unseen words: ['would', 'connect', 'drivers']
neg -> pos (p=0.67)  A faulty monitor with dead pixels.
      unseen words: ['faulty', 'monitor', 'dead', 'pixels']
neg -> pos (p=0.65)  No response from the seller and no refund.
      unseen words: ['response', 'seller']
neg -> pos (p=0.59)  Hate it, it fell short of my expectations.
      unseen words: ['hate', 'fell', 'short', 'expectations']
pos -> neg (p=0.59)  Setup was painless and the app is intuitive.
      unseen words: ['painless', 'intuitive']
```

Most errors share a cause: the words that carry the sentiment ("faulty", "painless", "crackles", "buggy", "recommended") never occurred in training, so the model ignores them and decides on the leftovers. The first error is different: every word of "Not good at all" was seen, but a bag of words cannot tell that "not" flips "good". With 120 training sentences most words are rare. A bag of words treats "faulty" and "broken" as unrelated columns; nothing lets knowledge about one transfer to the other. That is the gap word embeddings close.

### Step 5: does adding bigrams help?

```python
for ngram_range in [(1, 1), (1, 2)]:
    v = build_vocabulary(train_x, ngram_range)
    Xtr, Xte = count_matrix(train_x, v, ngram_range), count_matrix(test_x, v, ngram_range)
    for name, f in [("counts", lambda X: X), ("binary", lambda X: (X > 0).astype(int))]:
        acc = (MultinomialNaiveBayes().fit(f(Xtr), train_y).predict(f(Xte)) == test_y_arr).mean()
        print(f"ngram_range={ngram_range}, {name:6s}: vocabulary {len(v):4d}, accuracy {acc:.3f}")
```

Expected output:

```text
ngram_range=(1, 1), counts: vocabulary  400, accuracy 0.750
ngram_range=(1, 1), binary: vocabulary  400, accuracy 0.775
ngram_range=(1, 2), counts: vocabulary 1056, accuracy 0.725
ngram_range=(1, 2), binary: vocabulary 1056, accuracy 0.725
```

Bigrams more than double the vocabulary but do not help here: almost every bigram is seen once, so its estimate is mostly smoothing. Binary features (does the word occur at all?) do slightly better than counts, a pattern reported for sentiment by [Pang et al. (2002)](#references); the difference here is one review of 40, which is noise. On a test set of 40, one review is 2.5 percentage points: these numbers can rank methods only roughly (exercise 2 asks you to put an error bar on them). With tens of thousands of reviews, bigrams usually do help sentiment, because then "not good" has been seen often enough to estimate ([Wang and Manning 2012](#references)).

### Step 6: n-grams as a language model

Counting n-grams also gives a language model: the probability of the next word given the previous one is estimated by counting. With `<s>` and `</s>` marking the start and end of a sentence and add-k smoothing,

```text
P(w_i | w_{i-1}) = (count(w_{i-1} w_i) + k) / (count(w_{i-1}) + k·V)
```

```python
corpus = [tokenize(t) for t in train_x]
for s in ["the battery lasts all day", "day all lasts battery the", "the battery lasts all night"]:
    print(f"{bigram_lm_prob(tokenize(s), corpus):.3e}  {s}")
```

Expected output:

```text
5.015e-12  the battery lasts all day
1.360e-16  day all lasts battery the
1.123e-12  the battery lasts all night
```

The same words in a scrambled order are tens of thousands of times less probable: a bigram model knows a little about order, which a bag of words does not. [12.1](../../12-llms/01-language-modeling/README.md) develops this into perplexity, smoothing choices and the neural language models that replaced counting.

## Use it

scikit-learn's `TfidfVectorizer` does Steps 1 to 3 in one object, and `MultinomialNB` is Step 4. Both should agree with our code to rounding error.

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

for ngram_range in [(1, 1), (1, 2)]:
    sk = TfidfVectorizer(ngram_range=ngram_range)
    X_sk = sk.fit_transform(train_x)
    v = build_vocabulary(train_x, ngram_range)
    ours = tfidf_transform(count_matrix(train_x, v, ngram_range),
                           inverse_document_frequency(count_matrix(train_x, v, ngram_range)))
    same_vocab = list(sk.get_feature_names_out()) == list(v)
    print(ngram_range, "same vocabulary:", same_vocab,
          "max |difference| < 1e-12:", float(np.abs(X_sk.toarray() - ours).max()) < 1e-12)

cv = CountVectorizer()
nb_sk = MultinomialNB(alpha=1.0).fit(cv.fit_transform(train_x), train_y)
p_sk = nb_sk.predict_proba(cv.transform(test_x))
print("naive Bayes probabilities match:", np.allclose(p_sk, nb.predict_proba(test_counts)))

clf = make_pipeline(TfidfVectorizer(), LogisticRegression(C=1.0))
clf.fit(train_x, train_y)
print("TF-IDF + logistic regression accuracy:", clf.score(test_x, test_y))
print(clf.predict(["it broke after a week", "works great, very happy"]))
```

Expected output:

```text
(1, 1) same vocabulary: True max |difference| < 1e-12: True
(1, 2) same vocabulary: True max |difference| < 1e-12: True
naive Bayes probabilities match: True
TF-IDF + logistic regression accuracy: 0.775
['neg' 'pos']
```

`X_sk` is a SciPy sparse matrix: for a real corpus with 100,000 terms, a dense matrix like ours would not fit in memory. Two library details matter in practice. `fit_transform` on the training set and `transform` on the test set keep the test set out of the vocabulary and the IDF; fitting the vectorizer on all the data is a leak. And a `Pipeline` makes that impossible to get wrong inside cross-validation, because the vectorizer is refitted on each training fold.

## Common mistakes

- **Fitting the vectorizer on the test set.** The vocabulary and IDF then contain information from the test documents. Fit on training data only, or put the vectorizer in a `Pipeline`.
- **Using a stop-word list without reading it.** Lists such as scikit-learn's `stop_words="english"` contain "not", "no" and "never", which is fatal for sentiment. Removing stop words rarely helps TF-IDF models, because IDF already down-weights common words.
- **Forgetting what the tokenizer drops.** The default pattern deletes one-character tokens, punctuation, emoji and "2/10". Print the tokens of a few real documents before training.
- **No smoothing, or reading naive Bayes probabilities as calibrated.** α = 0 makes any unseen-in-class word veto a class. And because the independence assumption counts correlated words many times, naive Bayes probabilities are pushed towards 0 and 1; use them for ranking, or calibrate them ([6.6](../../06-classical-ml/06-evaluation-metrics/README.md)).
- **Splitting related documents across train and test.** Near-duplicates, or several reviews of one product, must stay on one side of the split. In our paired data, 5-fold cross-validation that splits pairs scores about 0.34, far below chance, because each test review's twin sits in training with the opposite label and shares its topic words (exercise 2).
- **Comparing feature sets on a tiny test set.** One document of 40 is 2.5 points. Use cross-validation and report an interval before claiming that bigrams or TF-IDF "won".

## Summary

- A bag of words maps a document to its term counts and forgets order; n-grams put a little local order back at the cost of a much larger, sparser vocabulary.
- TF-IDF multiplies counts by idf(t) = ln((1 + n)/(1 + df(t))) + 1 (scikit-learn's default) and normalises rows to unit length, so cosine similarity is a dot product.
- Multinomial naive Bayes is a linear classifier on counts with weights log θ_c,t, θ_c,t = (N_c,t + α)/(N_c + αV); smoothing keeps unseen words from vetoing a class.
- Classical text models are fast, transparent baselines, and BM25-style lexical scoring is still part of modern retrieval.
- Their limit is that every word is an unrelated column: unseen or synonymous words carry no information, which is what word embeddings fix.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation*, 28(1), 11-21. https://doi.org/10.1108/eb026526
- Salton, G., Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management*, 24(5), 513-523. https://doi.org/10.1016/0306-4573(88)90021-0
- Maron, M. E. (1961). Automatic indexing: an experimental inquiry. *Journal of the ACM*, 8(3), 404-417. https://doi.org/10.1145/321075.321084
- McCallum, A., Nigam, K. (1998). A comparison of event models for naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*.
- Pang, B., Lee, L., Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *Proceedings of EMNLP 2002*, 79-86. https://aclanthology.org/W02-1011/
- Wang, S., Manning, C. D. (2012). Baselines and bigrams: simple, good sentiment and topic classification. *Proceedings of ACL 2012*, 90-94. https://aclanthology.org/P12-2018/
- Manning, C. D., Raghavan, P., Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. Chapters 6 (TF-IDF, vector space model) and 13 (naive Bayes text classification). https://nlp.stanford.edu/IR-book/
- Jurafsky, D., Martin, J. H. *Speech and Language Processing*, 3rd edition draft. Chapters on n-gram language models, naive Bayes and vector semantics. https://web.stanford.edu/~jurafsky/slp3/
- scikit-learn documentation, "Text feature extraction". https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction
