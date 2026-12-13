# 0.3 Your first model in an hour

> Track: **Core** · Time: ~60 min · Prerequisites: [0.2 Set up your machine](../02-setup/README.md)
>
> You will be able to: load a dataset, split it into training and test sets, train a classifier, measure its accuracy against a baseline, and inspect its mistakes, explaining each step in plain words.

**Origin.** The handwritten digits used here were collected by Ethem Alpaydın and Cenk Kaynak and published in the UCI Machine Learning Repository in 1998 ([Alpaydın and Kaynak 1998](#references)). The model, "find the most similar example you have seen and copy its answer", is the nearest-neighbour rule, first described by Fix and Hodges in 1951 and analysed by Cover and Hart in 1967 ([Fix and Hodges 1951](#references); [Cover and Hart 1967](#references)).

## Why this matters

You are about to spend many chapters on parts: vectors, gradients, probability, loss functions. Parts make sense once you have seen the whole thing they belong to. Children learn baseball by playing a simplified game, not by drilling each skill for a year first; David Perkins calls this "playing the whole game" ([Perkins 2009](#references)). This chapter is the whole game of supervised machine learning, played once, end to end, in under 100 lines. Every step links forward to the chapter that explains it properly. Do not worry if a line of code is not fully clear yet; the next three chapters teach Python and NumPy from zero.

## Intuition

The task: a computer gets a tiny 8 × 8 picture of a handwritten digit and must say which digit it is, 0 to 9.

Nobody writes rules like "a 7 has a horizontal stroke at the top". Instead we give the computer **examples**: many pictures, each with the correct answer attached. It uses them to make guesses about new pictures. To find out whether its guesses are any good, we keep some labelled pictures hidden during training and test it on those, like an exam with questions the student has not seen.

```mermaid
flowchart LR
    A[Load labelled examples] --> B[Split: training set and test set]
    B --> C[Train a model on the training set]
    C --> D[Predict labels for the test set]
    D --> E[Compare with the true labels: accuracy]
    E --> F[Look at the mistakes]
    F -.->|ideas for improvement| C
```

## The idea, precisely

A few words you will meet in every later chapter:

| Word | Meaning in this chapter |
| --- | --- |
| **example** (or sample, row) | one picture |
| **feature** | one number describing an example; here one pixel's darkness, from 0 (blank) to 16 (full ink) |
| **label** (or target) | the right answer for an example: the digit 0 to 9 |
| **X** | a table of features: one row per example, one column per feature |
| **y** | the list of labels, one per row of X |
| **training set** | the examples the model learns from |
| **test set** | examples held back, used only to measure the model |
| **model** | a procedure that turns features into a predicted label |
| **accuracy** | the fraction of test examples the model labels correctly |
| **baseline** | the score of a deliberately simple guess, to beat |

This is **supervised learning** (the examples come with answers) and, because the answer is one of a fixed set of categories, a **classification** problem. [6.1 What learning from data means](../../06-classical-ml/01-what-is-learning/README.md) defines all of this carefully.

## Build it

The functions are in [`src/first_model.py`](src/first_model.py). Run each block in order, in the notebook or in your editor.

### Step 1: load the data and look at it

scikit-learn ships with this dataset, so nothing is downloaded.

```python
import numpy as np
from sklearn.datasets import load_digits
from first_model import digit_to_text

digits = load_digits()
X, y = digits.data, digits.target
print("X has shape", X.shape, "and y has shape", y.shape)
print("pixel values range from", X.min(), "to", X.max())
print("examples per digit:", np.bincount(y))
print()
print("example 0 has label", y[0])
print(digit_to_text(X[0]))
```

Expected output:

```text
X has shape (1797, 64) and y has shape (1797,)
pixel values range from 0.0 to 16.0
examples per digit: [178 182 177 183 181 182 181 179 174 180]

example 0 has label 0
    --##++..
    ##%%**%%--
  ::%%..  **==
  ::##    ====
  --==    ++==
  ::**  ..##==
  ..%%--**##
    --##**
```
1,797 pictures, each flattened into a row of 64 numbers (8 × 8 pixels). The classes are balanced: about 180 of each digit. `digit_to_text` draws the 64 numbers back as a picture, darker characters for more ink. Always look at your data before modelling it; [5.3 Exploratory data analysis](../../05-data-science/03-exploratory-data-analysis/README.md) is the chapter on doing that well.

### Step 2: split into training and test sets

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
print("training:", X_train.shape, " test:", X_test.shape)
```

Expected output:

```text
training: (1347, 64)  test: (450, 64)
```
A quarter of the pictures go into the test set and stay untouched until we measure. `random_state=0` makes the shuffle the same on every run, so your numbers match the book's. `stratify=y` keeps the same mix of digits in both parts. Why a test set at all: a model can do well on examples it has memorised and badly on new ones; only unseen examples tell you how it will do in use. [6.3 Bias, variance, and overfitting](../../06-classical-ml/03-bias-variance-and-overfitting/README.md) explains why.

### Step 3: a baseline to beat

Before any real model, ask what a thoughtless guess scores. The simplest: always answer the digit that is most common in the training set.

```python
from first_model import accuracy, majority_baseline

baseline_pred = majority_baseline(y_train, len(y_test))
print("baseline always says", baseline_pred[0])
print(f"baseline accuracy: {accuracy(y_test, baseline_pred):.3f}")
```

Expected output:

```text
baseline always says 3
baseline accuracy: 0.102
```
About 10%, as expected with ten balanced classes. Any model worth using must clearly beat this. On unbalanced data (say 99% of emails are not spam) the same baseline scores 99%, which is why "99% accurate" alone means little. [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md) covers that trap.

### Step 4: a model in one idea

Our model: to label a new picture, find the training picture that looks most like it and copy that picture's label. "Looks most like" needs a number. For two pictures, subtract them pixel by pixel, square each difference so that positive and negative do not cancel, and add up all 64 squares. Small total: similar pictures. This is the **nearest-neighbour** classifier.

"Training" this model just means storing the training set. All the work happens when it predicts.

```python
from first_model import nearest_neighbor_predict

y_pred = nearest_neighbor_predict(X_train, y_train, X_test)
print("first 10 predictions:", y_pred[:10])
print("first 10 true labels:", y_test[:10])
```

Expected output:

```text
first 10 predictions: [2 0 4 9 4 1 2 4 6 7]
first 10 true labels: [2 0 4 9 4 1 2 4 6 7]
```
The function compares each of the 450 test pictures with each of the 1,347 training pictures in one NumPy expression; [0.6 NumPy essentials](../06-numpy-essentials/README.md) explains how. The "distance" is the squared Euclidean distance of [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), and [6.8 k-nearest neighbors](../../06-classical-ml/08-k-nearest-neighbors/README.md) studies this model in depth.

### Step 5: evaluate

```python
acc = accuracy(y_test, y_pred)
n_wrong = int((y_pred != y_test).sum())
print(f"accuracy: {acc:.3f}  ({n_wrong} mistakes out of {len(y_test)})")
```

Expected output:

```text
accuracy: 0.982  (8 mistakes out of 450)
```
98% on pictures the model has never seen, against 10% for the baseline. For this small, clean dataset a very simple idea already works well. Real data is rarely this clean, and most of the book is about what to do when it is not.

### Step 6: look at the mistakes

A single accuracy number hides *which* errors the model makes. A **confusion matrix** counts them: row = true digit, column = predicted digit. The diagonal holds the correct answers.

```python
from first_model import confusion_counts

cm = confusion_counts(y_test, y_pred, n_classes=10)
print("true\\pred" + "".join(f"{d:>4}" for d in range(10)))
for digit, row in enumerate(cm):
    print(f"{digit:>9}" + "".join(f"{c:>4}" for c in row))
```

Expected output:

```text
true\pred   0   1   2   3   4   5   6   7   8   9
        0  45   0   0   0   0   0   0   0   0   0
        1   0  46   0   0   0   0   0   0   0   0
        2   0   0  44   0   0   0   0   0   0   0
        3   0   0   0  45   0   0   0   1   0   0
        4   0   0   0   0  45   0   0   0   0   0
        5   0   0   0   0   0  46   0   0   0   0
        6   0   0   0   0   0   0  45   0   0   0
        7   0   0   0   0   0   0   0  45   0   0
        8   0   1   0   1   0   0   0   0  40   1
        9   0   0   0   3   0   1   0   0   0  41
```
The errors cluster: 7 of the 8 mistakes are true 8s or 9s, and 4 of them were called 3. Now look at one mistake next to the training picture the model copied its answer from:

```python
wrong = np.flatnonzero(y_pred != y_test)
i = wrong[0]
# the same distance as inside nearest_neighbor_predict; 0.6 explains .sum(axis=1)
distances = ((X_train - X_test[i]) ** 2).sum(axis=1)
j = distances.argmin()
print(f"test picture: true {y_test[i]}, predicted {y_pred[i]}    nearest training picture: label {y_train[j]}")
for left, right in zip(digit_to_text(X_test[i]).splitlines(), digit_to_text(X_train[j]).splitlines()):
    print(f"{left:<16}      {right}")
```

Expected output:

```text
test picture: true 9, predicted 3    nearest training picture: label 3
    ::::**                ..++@@--
  ::%%==%%::            ::%%******
  ====  **--            ##**  ##--
  ::**==%%**            --==::@@--
    ..==::##::                ==##..
          --++                  ==**
    ++--..  @@            ==##::  %%::
      ::**@@@@::            ==@@@@##::
```
At 8 × 8 pixels this 9 is hard to read even for a person, and its lower half, a curve sweeping right and back to the left, resembles the 3 next to it. Looking at errors like this is how you get ideas for the next model: more data, better features, a model that cares about shape rather than exact pixel positions (the idea behind [9.1 Convolutional neural networks](../../09-architectures/01-convolutional-networks/README.md)).

## Use it

You will rarely write a nearest-neighbour classifier yourself. scikit-learn has one, and every scikit-learn model has the same two methods: `fit` (learn from training data) and `predict`.

```python
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)
sk_pred = knn.predict(X_test)

print("same predictions as ours:", bool((sk_pred == y_pred).all()))
print("same accuracy:", accuracy_score(y_test, sk_pred) == accuracy(y_test, y_pred))
print("same confusion matrix:", bool((confusion_matrix(y_test, sk_pred) == cm).all()))
```

Expected output:

```text
same predictions as ours: True
same accuracy: True
same confusion matrix: True
```
Because every model shares `fit` and `predict`, swapping in a different one is a one-line change. Here are two more: k-nearest neighbours with a vote among the 3 closest pictures, and logistic regression, a model that learns one weight per pixel per digit ([6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md)).

```python
from sklearn.linear_model import LogisticRegression

models = {
    "1-nearest neighbour": KNeighborsClassifier(n_neighbors=1),
    "3-nearest neighbours": KNeighborsClassifier(n_neighbors=3),
    "logistic regression": LogisticRegression(max_iter=5000),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name:<22} test accuracy {model.score(X_test, y_test):.3f}")
```

Expected output:

```text
1-nearest neighbour    test accuracy 0.982
3-nearest neighbours   test accuracy 0.987
logistic regression    test accuracy 0.958
```
A warning that the rest of the book takes seriously: we just compared three models **on the test set**. If we now pick the best one and report its test score, that score is optimistic, because we used the test set to choose. The fix is to choose with a separate *validation* set or with cross-validation, and touch the test set once at the very end: [6.7 Cross-validation and hyperparameter tuning](../../06-classical-ml/07-cross-validation-and-tuning/README.md). The differences here (6 to 19 mistakes out of 450) are also small enough that a different random split could reorder them.

### Where each step is taught

| Step today | Taught properly in |
| --- | --- |
| Arrays, shapes, `X[i]`, `.sum(axis=1)` | [0.4 Python basics](../04-python-basics/README.md), [0.6 NumPy essentials](../06-numpy-essentials/README.md) |
| Looking at the data | [5.3 Exploratory data analysis](../../05-data-science/03-exploratory-data-analysis/README.md) |
| Training versus test data, overfitting | [6.1 What learning from data means](../../06-classical-ml/01-what-is-learning/README.md), [6.3 Bias, variance, and overfitting](../../06-classical-ml/03-bias-variance-and-overfitting/README.md) |
| Distance between examples | [2.2 Vectors](../../02-math-foundations/02-vectors/README.md), [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md) |
| Nearest neighbours | [6.8 k-nearest neighbors](../../06-classical-ml/08-k-nearest-neighbors/README.md) |
| Accuracy, confusion matrix, baselines | [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md) |
| Choosing between models fairly | [6.7 Cross-validation and hyperparameter tuning](../../06-classical-ml/07-cross-validation-and-tuning/README.md) |
| A whole project, from raw data to report | [6.21 Capstone: an end-to-end tabular ML project](../../06-classical-ml/21-capstone-tabular-project/README.md) |

## Common mistakes

- **Testing on the training data.** A 1-nearest-neighbour model scores 100% on its own training set, because every picture's nearest neighbour is itself (as long as no two identical pictures have different labels, which holds for this dataset). That number says nothing about new pictures. Always measure on held-out data.
- **Skipping the baseline.** "95% accuracy" is excellent with ten balanced classes and useless when 95% of examples belong to one class. Compute the baseline first.
- **Tuning on the test set.** Trying many models or settings and keeping the best test score turns the test set into training data for your choices. Use a validation set or cross-validation.
- **Forgetting `random_state`.** Without it the split changes on every run, and so do your numbers. Fix it while developing, and check later that conclusions hold across several seeds.
- **Trusting the average.** 98% overall can hide a class the model gets badly wrong. Look at the confusion matrix and at individual mistakes.

## Summary

- Supervised learning: learn from examples with known answers (X and y), then predict answers for new examples.
- Split before you train; measure only on the test set, and only once you have finished choosing.
- Always compare against a baseline; here the majority guess scores about 10%, the nearest-neighbour model 98%.
- A confusion matrix and a look at individual errors show *which* mistakes the model makes, and suggest what to try next.
- In scikit-learn every model is used the same way: `model.fit(X_train, y_train)`, then `model.predict(X_test)` or `model.score(X_test, y_test)`.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Alpaydın, E., Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/ml/datasets/Optical+Recognition+of+Handwritten+Digits
- Fix, E., Hodges, J. L. (1951). *Discriminatory Analysis. Nonparametric Discrimination: Consistency Properties*. Technical Report 4, USAF School of Aviation Medicine, Randolph Field, Texas.
- Cover, T. M., Hart, P. E. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27. https://doi.org/10.1109/TIT.1967.1053964
- Perkins, D. N. (2009). *Making Learning Whole: How Seven Principles of Teaching Can Transform Education*. Jossey-Bass.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 2, an end-to-end project, takes the same whole-game approach on a regression problem.
