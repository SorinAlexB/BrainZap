# 9.14 Capstone: train a model from scratch

> Track: **Core** · Time: ~75 min · Prerequisites: [8.11 Training recipes and debugging](../../08-deep-learning-core/11-training-recipes-and-debugging/README.md), [8.10 Regularization for deep nets](../../08-deep-learning-core/10-regularization-for-deep-nets/README.md), [9.1 Convolutional neural networks](../01-convolutional-networks/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: take a small image-classification problem from raw data to a reported test score with the standard recipe (honest splits, baselines, sanity checks, learning-rate choice, regularization decided by multi-seed ablations, one test evaluation with an error bar, error analysis), and grade your own project against a rubric.

**Origin.** The order of work in this chapter is the one Karpathy ([2019](#references)) describes in "A Recipe for Training Neural Networks": become one with the data, build the simplest end-to-end pipeline and a baseline, overfit before you regularize, then regularize and tune. The data are the 8×8 handwritten-digit images from the UCI repository ([Alpaydin and Kaynak 1998](#references)) that ship with scikit-learn. They are small enough that every experiment here runs in seconds.

## Why this matters

Most of the work in a deep-learning project is not the model. It is deciding what to measure, building a baseline that the model must beat, noticing that a pipeline has a bug before spending a day tuning around it, and not fooling yourself with a number. Part 8 gave you each tool one at a time. This chapter uses all of them on one problem, in the order a practitioner would, and ends with a rubric you can apply to your own project.

## Intuition

Think of the project as a funnel. Each stage removes one way of being wrong before the next stage starts.

```mermaid
flowchart TD
    A[1. data and splits<br/>no leakage, stats from train only] --> B[2. baselines<br/>chance and a simple model]
    B --> C[3. model and sanity checks<br/>initial loss, parameter count]
    C --> D[4. overfit one batch<br/>can the pipeline learn at all?]
    D --> E[5. learning-rate range test]
    E --> F[6. first real run<br/>read the curves]
    F --> G[7. ablations over seeds<br/>keep only what helps]
    G --> H[8. final model, test set once<br/>score with an error bar]
    H --> I[9. error analysis<br/>what is it getting wrong, and how sure is it?]
```

Two habits run through all of it. First, the **validation set is for decisions and the test set is for one report**: every choice (learning rate, regularization, which model) is made on validation data, and the test score is computed once at the end. Second, **one run is an anecdote**: a difference between two settings counts only if it is larger than the run-to-run noise, which you measure by repeating each setting with several seeds.

## The idea, precisely

**Splits.** The 1,797 images are split 60 / 20 / 20 into train, validation and test, stratified by digit so each part has the same class mix. To mimic a small labelled set, the training part is then cut to 300 images (about 30 per class). Pixels are scaled to [0, 1] and then standardized as (x − μ) / σ, where μ and σ are computed on the *training images only*. Computing them on all data would leak a little information about validation and test into training.

**Error bar on an accuracy.** If a model answers k of n test images correctly, the accuracy is p = k/n and its sampling uncertainty is about √(p(1−p)/n). For p = 0.97 and n = 360 that is 0.009, so a 95% interval is about ±0.018. The Wilson interval (used below) is the better-behaved version near 0 and 1. Differences of one or two images between models are noise.

**Decision rule for ablations.** For each setting, train with 5 seeds and record the validation accuracy. Compare the mean of a candidate with the mean of the baseline, relative to the spread (standard deviation) across seeds. A change is *adopted* if it improves the mean validation accuracy by at least half a percentage point and is not worse in validation loss. Apply the rule greedily: adopt the best change first, then test the remaining ones on top of it. This is a rule of thumb, chosen before looking at the results; the point is to have a rule and not choose by feel.

**The recipe pieces** are from Part 8, and each is a small function in [`src/capstone_digits.py`](src/capstone_digits.py):

- *initial loss*: with 10 balanced classes and small initial logits the cross-entropy should be near ln 10 = 2.303 ([8.11](../../08-deep-learning-core/11-training-recipes-and-debugging/README.md));
- *overfit one batch*: a model that cannot drive the loss on 16 images to nearly 0 has a bug;
- *learning-rate range test*: raise the learning rate geometrically while training and note where the loss is lowest and where it explodes;
- *warmup and cosine decay*: the learning rate rises linearly for the first 10% of steps, then follows half a cosine down to zero;
- *regularization*: dropout before the classifier, weight decay (the decoupled form of AdamW), and random-shift augmentation ([8.10](../../08-deep-learning-core/10-regularization-for-deep-nets/README.md)).

## Build it

### Step 1: data and honest splits

One thread keeps the results repeatable: with several threads PyTorch adds floating-point numbers in a different order, and in a long training run the tiny differences can change the numbers in this chapter by a few tenths of a point.

```python
import numpy as np
import torch
from capstone_digits import (Config, SmallCNN, ascii_digit, confusion_matrix, count_params, evaluate,
                             expected_calibration_error, initial_loss, lr_range_test, overfit_batch,
                             per_class_recall, split_digits, suggest_lr, top_confusions, train,
                             wilson_interval)

torch.set_num_threads(1)   # same thread count everywhere, so the printed numbers reproduce

split = split_digits(seed=0, n_train=300)
print("train / validation / test sizes:", len(split.Xtr), len(split.Xva), len(split.Xte))
print("train images per class:", np.bincount(split.ytr.numpy()))
print("test images per class: ", np.bincount(split.yte.numpy()))
print(f"standardization used mean {split.mean:.3f} and std {split.std:.3f} of the training pixels")
print(f"train pixels after standardizing: mean {split.Xtr.mean():.3f}, std {split.Xtr.std():.3f}")
print(f"test pixels after standardizing:  mean {split.Xte.mean():.3f}, std {split.Xte.std():.3f}")
print(ascii_digit(split.Xtr[0, 0].numpy(), split.mean, split.std))
print("label:", int(split.ytr[0]))
```

```text
train / validation / test sizes: 300 359 360
train images per class: [30 30 30 31 30 30 30 30 29 30]
test images per class:  [35 37 35 37 36 37 36 36 35 36]
standardization used mean 0.306 and std 0.377 of the training pixels
train pixels after standardizing: mean 0.000, std 1.000
test pixels after standardizing:  mean 0.001, std 1.000
    ..**@@##    
    %%##  ..    
  ::@@..        
    @@%%@@%%..  
  --@@##--@@--  
    ##    %%==  
      ..%%%%    
      %%**      
label: 5
```

Look at the data before modelling. The images are 8 by 8, so a digit is a handful of strokes; some classes will look alike. The test pixels have a mean and std close to, but not exactly, 0 and 1, which is correct: they were standardized with the training numbers.

### Step 2: baselines

A model number means nothing without a reference. Two baselines: the majority class (what you get by ignoring the image) and logistic regression on the pixels, with its regularization strength chosen on the validation set.

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

Xtr, Xva = split.Xtr.flatten(1).numpy(), split.Xva.flatten(1).numpy()
ytr, yva = split.ytr.numpy(), split.yva.numpy()
print(f"majority class: validation accuracy {DummyClassifier(strategy='most_frequent').fit(Xtr, ytr).score(Xva, yva):.3f}")
best = None
for C in [0.01, 0.1, 1, 10]:
    acc = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr).score(Xva, yva)
    print(f"logistic regression, C={C:<5} validation accuracy {acc:.3f}")
    if best is None or acc > best[1]:
        best = (C, acc)
logreg = LogisticRegression(C=best[0], max_iter=2000).fit(Xtr, ytr)
print("chosen C:", best[0])
```

```text
majority class: validation accuracy 0.100
logistic regression, C=0.01  validation accuracy 0.905
logistic regression, C=0.1   validation accuracy 0.939
logistic regression, C=1     validation accuracy 0.933
logistic regression, C=10    validation accuracy 0.928
chosen C: 0.1
```

The bar to beat is the logistic-regression number, about 94% on validation. A deep model that does not beat a linear model on 300 images is not yet earning its keep.

### Step 3: the model and its first sanity check

The model is a small CNN: two 3×3 convolutions (8 and 16 channels) with batch normalization and ReLU, max pooling, dropout, and a linear layer to 10 classes.

```python
torch.manual_seed(0)
model = SmallCNN(width=8)
print("parameters:", count_params(model))
by_hand = (1 * 8 * 9 + 8) + 2 * 8 + (8 * 16 * 9 + 16) + 2 * 16 + (16 * 4 * 4 * 10 + 10)
print("by hand:   ", by_hand, "(conv1, BN1, conv2, BN2, linear)")
print(f"initial validation loss {initial_loss(model, split.Xva, split.yva):.3f}, ln 10 = {np.log(10):.3f}")
```

```text
parameters: 3866
by hand:    3866 (conv1, BN1, conv2, BN2, linear)
initial validation loss 2.302, ln 10 = 2.303
```

The parameter count matches the hand count, so no layer is hiding. The initial loss is within 0.1 of ln 10, as it should be for a model that knows nothing.

### Step 4: overfit one batch

```python
torch.manual_seed(0)
losses = overfit_batch(SmallCNN(), split.Xtr[:16], split.ytr[:16], steps=100, lr=1e-2)
print(f"loss on 16 fixed images: step 0 {losses[0]:.3f}, step 20 {losses[20]:.4f}, step 99 {losses[99]:.5f}")
```

```text
loss on 16 fixed images: step 0 2.350, step 20 0.0015, step 99 0.00010
```

The loss goes to nearly zero, so the data pipeline, the model and the optimizer work together. (If it had stalled, there is a bug to find before any tuning.)

### Step 5: the learning-rate range test

```python
lrs, smooth = lr_range_test(lambda: SmallCNN(), split.Xtr, split.ytr, lr_min=1e-5, lr_max=1.0, steps=80)
print("learning rate -> smoothed loss")
for i in range(0, 80, 10):
    print(f"  {lrs[i]:.1e} -> {smooth[i]:.3f}")
print(f"lowest loss at lr = {lrs[int(np.nanargmin(smooth))]:.3f}; suggested rate (one tenth of it) = {suggest_lr(lrs, smooth):.4f}")
```

```text
learning rate -> smoothed loss
  1.0e-05 -> 2.404
  4.3e-05 -> 2.408
  1.8e-04 -> 2.318
  7.9e-04 -> 2.069
  3.4e-03 -> 1.482
  1.5e-02 -> 0.616
  6.3e-02 -> 0.138
  2.7e-01 -> 0.761
lowest loss at lr = 0.097; suggested rate (one tenth of it) = 0.0097
```

The loss is flat while the rate is too small, falls fast, bottoms out near 0.1, and then climbs as the steps become too large. The rule of thumb picks one tenth of the bottom, about 0.01, and we use 10⁻² from here on.

### Step 6: the first real run, and reading it

Constant learning rate, no regularization, 40 epochs. The trainer keeps the weights of the epoch with the lowest validation loss.

```python
base_cfg = Config(lr=1e-2, schedule=False)
model, hist = train(split, base_cfg)
print(f"{'epoch':>5} {'train loss':>11} {'train acc':>10} {'val loss':>9} {'val acc':>8}")
for e in [0, 1, 2, 4, 9, 19, 39]:
    print(f"{e + 1:>5} {hist['train_loss'][e]:>11.3f} {hist['train_acc'][e]:>10.3f} {hist['val_loss'][e]:>9.3f} {hist['val_acc'][e]:>8.3f}")
print("epoch with the lowest validation loss:", int(np.argmin(hist["val_loss"])) + 1)
```

```text
epoch  train loss  train acc  val loss  val acc
    1       2.035      0.687     1.798    0.638
    2       0.748      0.913     1.058    0.852
    3       0.331      0.920     0.649    0.844
    5       0.106      0.993     0.238    0.933
   10       0.013      1.000     0.205    0.933
   20       0.003      1.000     0.187    0.933
   40       0.001      1.000     0.189    0.942
epoch with the lowest validation loss: 13
```

The model fits the training set perfectly within ten epochs while validation accuracy stays about six points lower: a gap between training and validation accuracy of that size says the model is limited by the amount of data, not by capacity. That points to regularization and augmentation as the next levers, not a bigger model.

### Step 7: ablations over seeds

Change one thing at a time, train each setting with five seeds, and compare the mean and spread of the validation accuracy.

```python
settings = {
    "baseline (constant lr)": dict(schedule=False),
    "+ warmup/cosine schedule": dict(schedule=True),
    "+ weight decay 0.1": dict(schedule=False, weight_decay=0.1),
    "+ dropout 0.3": dict(schedule=False, dropout=0.3),
    "+ shift augmentation 1 px": dict(schedule=False, shift=1),
    "+ shift augmentation 2 px": dict(schedule=False, shift=2),
    "shift 1 + dropout 0.3": dict(schedule=False, shift=1, dropout=0.3),
    "shift 1 + dropout + schedule": dict(schedule=True, shift=1, dropout=0.3),
}
table = {}
print(f"{'setting':32}{'val acc':>9}{'std':>8}{'val loss':>10}{'gain':>8}")
for name, kw in settings.items():
    accs, losses = [], []
    for seed in range(5):
        m, _ = train(split, Config(lr=1e-2, seed=seed, **kw))
        loss, acc, _ = evaluate(m, split.Xva, split.yva)
        accs.append(acc)
        losses.append(loss)
    table[name] = (np.mean(accs), np.std(accs), np.mean(losses))
    gain = table[name][0] - table["baseline (constant lr)"][0]
    print(f"{name:32}{table[name][0]:>9.4f}{table[name][1]:>8.4f}{table[name][2]:>10.3f}{gain:>+8.4f}")
```

```text
setting                           val acc     std  val loss    gain
baseline (constant lr)             0.9521  0.0120     0.147 +0.0000
+ warmup/cosine schedule           0.9526  0.0119     0.145 +0.0006
+ weight decay 0.1                 0.9543  0.0060     0.135 +0.0022
+ dropout 0.3                      0.9632  0.0057     0.119 +0.0111
+ shift augmentation 1 px          0.9738  0.0065     0.080 +0.0217
+ shift augmentation 2 px          0.9103  0.0099     0.276 -0.0418
shift 1 + dropout 0.3              0.9749  0.0077     0.073 +0.0228
shift 1 + dropout + schedule       0.9755  0.0071     0.088 +0.0234
```

Applying the rule: the schedule and weight decay change the mean by less than half a point, so they are not adopted here. Dropout and 1-pixel shifts both help individually, and shifts help most. Shifting by 2 pixels hurts a lot: on an 8-pixel-wide image that moves a quarter of the digit out of frame, so the augmentation no longer preserves the label. Greedily, the 1-pixel shift goes in first. Dropout on top of it adds 0.1 points and the schedule another 0.06, both below the threshold and both far smaller than the seed-to-seed standard deviation of about 0.7 points, so the final model is the baseline plus 1-pixel shifts only. At such margins the choice is a judgement call, not a finding: a different thread count or PyTorch version can move the dropout gain by half a point, which is why the code above pins one thread. [Exercise 6](exercises.md) turns the comparison into a paired per-seed gain. (Dropout would have been adopted had we not already had the augmentation: the two fight the same overfitting, so the second one has less left to fix.)

### Step 8: the final model and the one test evaluation

```python
final_cfg = Config(lr=1e-2, schedule=False, shift=1, seed=0)
final, hist = train(split, final_cfg)
val_loss, val_acc, _ = evaluate(final, split.Xva, split.yva)
test_loss, test_acc, test_probs = evaluate(final, split.Xte, split.yte)
k = round(test_acc * len(split.yte))
lo, hi = wilson_interval(k, len(split.yte))
print(f"validation accuracy {val_acc:.3f}, loss {val_loss:.3f}")
print(f"TEST accuracy {test_acc:.4f} = {k} / {len(split.yte)} correct, 95% Wilson interval [{lo:.3f}, {hi:.3f}], loss {test_loss:.3f}")
lr_k = round(logreg.score(split.Xte.flatten(1).numpy(), split.yte.numpy()) * len(split.yte))
print(f"logistic regression baseline on the same test set: {lr_k} / {len(split.yte)} = {lr_k / len(split.yte):.4f}")
```

```text
validation accuracy 0.975, loss 0.076
TEST accuracy 0.9722 = 350 / 360 correct, 95% Wilson interval [0.950, 0.985], loss 0.091
logistic regression baseline on the same test set: 336 / 360 = 0.9333
```

This is the number to report: the final model's test accuracy with its interval, next to the baseline's. Do not go back and tune after seeing it; if you do, the test set has become a second validation set and the number is no longer honest. The interval is about ±2 points wide, so differences of one or two images between this model and the baseline are noise; the gap between them is a few points.

### Step 9: error analysis

```python
y_true, y_pred = split.yte.numpy(), test_probs.argmax(1).numpy()
cm = confusion_matrix(y_true, y_pred)
print("confusion matrix (rows: true digit, columns: predicted):")
print(cm)
print("per-class recall:", np.round(per_class_recall(cm), 2))
print("largest confusions (true, predicted, count):", top_confusions(cm, 3))
conf = test_probs.max(1).values.numpy()
wrong = np.flatnonzero(y_true != y_pred)
print(f"mean confidence: correct {conf[y_true == y_pred].mean():.3f}, wrong {conf[wrong].mean() if len(wrong) else float('nan'):.3f}")
print(f"expected calibration error (5 bins): {expected_calibration_error(test_probs.numpy(), y_true):.3f}")
for i in wrong[:2]:
    print(f"\ntest image {i}: true {y_true[i]}, predicted {y_pred[i]} with confidence {conf[i]:.2f}")
    print(ascii_digit(split.Xte[i, 0].numpy(), split.mean, split.std))
```

```text
confusion matrix (rows: true digit, columns: predicted):
[[35  0  0  0  0  0  0  0  0  0]
 [ 0 37  0  0  0  0  0  0  0  0]
 [ 0  1 34  0  0  0  0  0  0  0]
 [ 0  0  0 34  0  1  0  0  0  2]
 [ 0  1  0  0 35  0  0  0  0  0]
 [ 0  0  0  0  0 37  0  0  0  0]
 [ 0  0  0  0  0  0 36  0  0  0]
 [ 0  0  0  0  0  0  0 36  0  0]
 [ 1  1  0  3  0  0  0  0 30  0]
 [ 0  0  0  0  0  0  0  0  0 36]]
per-class recall: [1.   1.   0.97 0.92 0.97 1.   1.   1.   0.86 1.  ]
largest confusions (true, predicted, count): [(8, 3, 3), (3, 9, 2), (2, 1, 1)]
mean confidence: correct 0.976, wrong 0.725
expected calibration error (5 bins): 0.013

test image 57: true 8, predicted 3 with confidence 0.67
      ..@@--    
    ..::**##    
  ..@@%%**++    
  ++@@  **::    
    ++@@@@      
      --@@##    
      ::%%@@::  
      ..%%**    

test image 72: true 8, predicted 0 with confidence 0.84
    ::--**--    
  ..%%==..@@    
  ::++    **..  
    %%++++%%    
    @@**@@==    
    **    **::  
    ##..  --++  
    --****==
```

Read the matrix for structure, not just the total. The weakest class is 8 (recall 0.86), mistaken three times for 3, which is a plausible confusion for a stroke picture at 8 by 8 pixels. Do the confusions make sense to a human looking at the pictures above? With so few mistakes the counts are small and the confusions are partly luck, so treat them as hypotheses to test with more data, not facts. The confidence line tells you whether the model knows when it is wrong: the mistakes carry lower confidence than the correct answers, which is what makes a "send low-confidence cases to a human" policy possible.

## Use it

The error analysis and the interval have library versions, and ours should agree with them.

```python
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from statsmodels.stats.proportion import proportion_confint

print("confusion matrix equals scikit-learn's:", bool((cm == sk_confusion_matrix(y_true, y_pred)).all()))
ref = proportion_confint(k, len(y_true), alpha=0.05, method="wilson")
print(f"Wilson interval: ours ({lo:.4f}, {hi:.4f}), statsmodels ({ref[0]:.4f}, {ref[1]:.4f})")
```

```text
confusion matrix equals scikit-learn's: True
Wilson interval: ours (0.9496, 0.9848), statsmodels (0.9496, 0.9848)
```

The two Wilson intervals agree to four decimals (statsmodels uses z = 1.959964 and we use 1.96, a difference that matters only in the fifth).

## A project template and rubric

To use this chapter as a template for another project, copy the nine stages and keep a one-page log with these headings: *question and metric*, *data and splits (with the leakage check)*, *baselines and their scores*, *sanity checks (initial loss, overfit one batch)*, *learning-rate choice*, *ablations (setting, mean, spread, decision)*, *final test score with interval*, *error analysis and what you would do next*, *how to reproduce (seeds, commands)*.

Grade a project against this table.

| criterion | weak | solid | strong |
| --- | --- | --- | --- |
| Splits | random split, statistics from all data | stratified, statistics from train only | plus an explicit leakage check (duplicates, groups, time) |
| Baselines | none | majority class | majority class and a tuned simple model |
| Sanity checks | none | initial loss | initial loss, overfit one batch, shapes and parameter count |
| Tuning | by hand on the test set | on the validation set | on the validation set with several seeds and a stated decision rule |
| Test set | looked at repeatedly | used at the end | used once, reported with an interval |
| Claims | "model A is better" from one run | a mean over seeds | a mean and spread, and the effect compared with the noise |
| Error analysis | accuracy only | confusion matrix | confusions, confidence and calibration, and example images with a hypothesis |
| Reproducibility | not seeded | seeded | seeded, with commands and expected numbers written down |

## Common mistakes

- **Tuning on the test set.** Each look at the test score that changes a decision uses up part of its honesty. Decide on validation; report test once.
- **Standardizing with all the data.** The mean and standard deviation must come from the training images only.
- **Comparing single runs.** Here the run-to-run standard deviation of validation accuracy is 0.6 to 1.2 points, the same size as the effect of several of the changes. Compare means over seeds.
- **Augmentation that changes the label.** A 2-pixel shift on an 8-pixel image removes part of the digit; accuracy fell. Check that each transformation keeps the answer the same.
- **Skipping the baseline.** A neural network at 97% sounds good until a logistic regression gets 93%. Know what the simple model scores.
- **Reading a confusion matrix of a handful of errors as a law.** With 10 mistakes, each off-diagonal cell is 3 or less; the pattern may not repeat on new data.

## Summary

- Work as a funnel: splits, baselines, sanity checks, overfit one batch, learning rate, first run, ablations, final test, error analysis. Each stage removes one way of being wrong.
- Validation data is for decisions, test data for a single report with an error bar. Statistics for standardization come from the training set only.
- Compare settings with several seeds and a decision rule made in advance. Many of the "recipe" ingredients make no measurable difference on a given problem; some, such as a sensible augmentation, make a clear one.
- A baseline is part of the result: the model's score means little without the simple model's score next to it.
- Error analysis (confusions, confidence, example images) tells you what to do next, and the rubric above tells you how complete the project is.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Karpathy, A. (2019). A recipe for training neural networks. https://karpathy.github.io/2019/04/25/recipe/
- Alpaydin, E., Kaynak, C. (1998). Optical recognition of handwritten digits. UCI Machine Learning Repository (the data set behind `sklearn.datasets.load_digits`).
- Smith, L. N. (2017). Cyclical learning rates for training neural networks. *WACV 2017*. https://arxiv.org/abs/1506.01186 (the learning-rate range test).
- Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*. https://arxiv.org/abs/1711.05101
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. (2014). Dropout: a simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15, 1929-1958.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209-212.
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapters on training deep networks.
