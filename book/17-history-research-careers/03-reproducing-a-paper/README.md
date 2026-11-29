# 17.3 Reproducing a paper

> Track: **Deep** · Time: ~80 min · Prerequisites: [17.2 How to read a paper](../02-reading-papers/README.md), [8.10 Regularization: dropout, weight decay, augmentation](../../08-deep-learning-core/10-regularization-for-deep-nets/README.md), [3.8 Sampling distributions and the bootstrap](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md)
>
> You will be able to: turn a paper's claims into testable hypotheses with success criteria fixed in advance, run a seeded and fairly tuned experiment on a CPU, report variance and paired differences instead of single numbers, keep a deviation log, and say honestly which claims were supported.

**Origin.** Dropout was proposed by Hinton, Srivastava, Krizhevsky, Sutskever and Salakhutdinov (2012, arXiv preprint) and described in full by Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov (2014) in the Journal of Machine Learning Research. The reproduction practices here draw on Pineau et al. (2021) on the NeurIPS reproducibility programme, Henderson et al. (2018) on variance in deep reinforcement learning, Bouthillier et al. (2021) on the sources of variance in benchmarks, and Dodge et al. (2019) on reporting results with a tuning budget ([references](#references)).

## Why this matters

Reading a paper tells you what the authors say happened. Reproducing it tells you what happens when you do it. The gap between the two is where you learn the most: which details the paper leaves out, how large the run-to-run noise is, and whether a gain survives a fair baseline. It is also the most direct way to build trust in a method before you build on it, and the skill is the same one that you need to evaluate your own models honestly.

We reproduce a small classic: **dropout**. We pick it because it fits on a CPU in a minute, the idea is simple (randomly zero hidden units during training), and the paper makes claims that are specific enough to test. We do not claim to reproduce the paper's numbers. We use scikit-learn's 8 by 8 digits, not the paper's datasets, so this is a check of whether the paper's *claims* hold in a small setting, and the deviation table says so.

## Intuition

"Reproduce" covers several different activities, and papers and people use the words differently, so say which one you did:

| Level | What you do | What it tells you |
| --- | --- | --- |
| Re-run | Run the authors' code on their data | The result is not a fluke of one run or a bug in the write-up |
| Re-implement | Write the method from the paper's description, same data | The paper contains enough information to rebuild the method |
| Generalise | Test the claim on a different dataset or scale | The claim is more than an accident of the original setup |

This chapter is the third level done on a small scale, plus a re-implementation of the training setup. The workflow has five steps, and the order matters: **decide what counts before you look at the results.**

```mermaid
flowchart LR
    A["1. Read: list the claims"] --> B["2. Plan: hypotheses, metrics,<br/>protocol, success criteria"]
    B --> C["3. Reproduce: seeded runs,<br/>fair baselines, same tuning budget"]
    C --> D["4. Compare: effect vs noise,<br/>paired differences"]
    D --> E["5. Report: results,<br/>deviations, what failed"]
```

## The idea, precisely

### What the paper says

In dropout, each training step keeps every hidden unit with probability p (the **retention probability**) and sets it to zero otherwise, independently. Every step therefore trains a different "thinned" network drawn from an exponentially large family that shares weights. At test time the paper uses the single full network with each outgoing weight multiplied by p, so that the expected input to every unit matches training. Most frameworks implement the equivalent **inverted dropout**: they divide the kept activations by p during training, and test time needs no change. The paper argues that this scaling approximates averaging the predictions of all the thinned networks, and reports that dropout reduces overfitting across many tasks. It also compares dropout with other regularisers such as L2 weight decay and max-norm constraints, and studies how the retention probability matters. Our reading of its claims:

- **C1.** Dropout improves test accuracy of an overfitting network compared with no regularisation.
- **C2.** It does so at least as well as a standard alternative, L2 weight decay, when both are tuned.
- **C3.** A moderate drop rate works best: a little helps, extreme rates hurt.
- **C4.** The single scaled network approximates the average over many thinned networks.

### Statistics for a reproduction

Let `x_i` be the accuracy of run `i`, one per seed. The **seed-to-seed standard deviation** is `s = sqrt( Σ (x_i − mean)² / (n − 1) )`. Report the mean with `s` and `n`, and an interval for the mean. With fewer than about 20 seeds use the t-interval `mean ± t · s / sqrt(n)`: a percentile bootstrap interval ([3.8](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md)) is too narrow at such sample sizes, which is why `summarize` below uses the t-interval.

To compare condition A with condition B, run them with the **same seeds** and the same data, so that `d_i = a_i − b_i` is a paired difference. Report the mean of `d`, a 95% interval `mean(d) ± t · s_d / sqrt(n)` with `t` the 97.5% point of the t-distribution with `n − 1` degrees of freedom, and the number of seeds where A wins. A difference is believable when its interval excludes zero and is large compared with the seed-to-seed spread.

Seed noise is only one source of variance. The test set is a finite sample, a different train/test split would give different numbers, and hyperparameters were chosen on some data. Bouthillier et al. (2021) show that ignoring these sources makes comparisons look more certain than they are. We handle them as follows: we tune on a separate validation set, never on the test set; we spend the **same tuning budget** on every method that is tuned, four configurations per family (an equal-effort baseline is the single most common thing missing from a claimed improvement); and we repeat the headline comparison on several data splits.

### The deviation log

Every difference between the paper's setup and yours is written down with a reason and an expected effect. A reader can then judge whether your result speaks to the paper's claim.

## Build it

The code is in [`src/reproduce.py`](src/reproduce.py): the experiment (a fully connected network on digits with optional dropout and weight decay), seeded runs, summaries, paired comparisons and a report builder.

### Step 1: set up and check the harness

Training set of 400 digits, validation set of 300, test set of 719, all stratified (the remaining 378 of the 1,797 images are not used); a network with two hidden layers of 256 units trained by SGD with momentum for 50 epochs. The small training set makes overfitting visible. First checks: the run is deterministic given a seed, and the unregularised network overfits.

```python
import dataclasses
import numpy as np
import torch
from reproduce import (Config, Deviation, ReproductionReport, deterministic_probs, make_split,
                       mc_dropout_probs, paired_comparison, run, run_seeds, summarize, train_model)

base = Config(hidden=(256, 256), epochs=50)
data = make_split(0)
a = run(base, data, seed=0)
b = run(base, data, seed=0)
print({k: round(v, 4) for k, v in a.items()})
print("identical rerun:", a == b)
```

```text
{'train_acc': 1.0, 'val_acc': 0.9333, 'test_acc': 0.9485, 'test_loss': 0.2166}
identical rerun: True
```

Training accuracy is 100% and test accuracy about 95%, so there is a gap for a regulariser to close. An identical rerun gives identical numbers, which is the minimum for a reproduction: if you cannot reproduce your own run, you cannot compare two methods.

### Step 2: tune every method on validation data, with the same budget

The "no regularisation" baseline gets one configuration; L2 weight decay gets four values (1e-4, 3e-4, 1e-3, 1e-2); dropout gets four (drop rates 0.2, 0.5, 0.7 on hidden layers, and 0.5 with 0.2 input dropout). Each configuration is run with five seeds and scored by the mean *validation* accuracy; the best of each family is chosen. The test set is not touched.

```python
grid = {
    "none": [base],
    "l2": [dataclasses.replace(base, weight_decay=w) for w in (1e-4, 3e-4, 1e-3, 1e-2)],
    "dropout": [dataclasses.replace(base, drop_hidden=d) for d in (0.2, 0.5, 0.7)]
               + [dataclasses.replace(base, drop_hidden=0.5, drop_input=0.2)],
}
val = {}
for family, cfgs in grid.items():
    for c in cfgs:
        v = run_seeds(c, data, range(5), "val_acc")
        val[c] = v
        print(f"{family:8s} wd={c.weight_decay:<7} drop={c.drop_hidden:<4} in_drop={c.drop_input:<4} "
              f"val acc {v.mean():.4f} +- {v.std(ddof=1):.4f}")
best = {f: max(cfgs, key=lambda c: val[c].mean()) for f, cfgs in grid.items()}
print("chosen:", {f: (c.weight_decay, c.drop_hidden, c.drop_input) for f, c in best.items()})
```

```text
none     wd=0.0     drop=0.0  in_drop=0.0  val acc 0.9333 +- 0.0024
l2       wd=0.0001  drop=0.0  in_drop=0.0  val acc 0.9333 +- 0.0024
l2       wd=0.0003  drop=0.0  in_drop=0.0  val acc 0.9327 +- 0.0028
l2       wd=0.001   drop=0.0  in_drop=0.0  val acc 0.9360 +- 0.0043
l2       wd=0.01    drop=0.0  in_drop=0.0  val acc 0.9327 +- 0.0068
dropout  wd=0.0     drop=0.2  in_drop=0.0  val acc 0.9393 +- 0.0101
dropout  wd=0.0     drop=0.5  in_drop=0.0  val acc 0.9460 +- 0.0060
dropout  wd=0.0     drop=0.7  in_drop=0.0  val acc 0.9433 +- 0.0053
dropout  wd=0.0     drop=0.5  in_drop=0.2  val acc 0.9447 +- 0.0099
chosen: {'none': (0.0, 0.0, 0.0), 'l2': (0.001, 0.0, 0.0), 'dropout': (0.0, 0.5, 0.0)}
```

Dropout with a hidden drop rate of 0.5 has the best validation accuracy, 0.946, against 0.933 for no regularisation and 0.936 for the best weight decay. Note the spreads: many differences between neighbouring rows are of the size of the seed-to-seed standard deviation, so the *ranking inside* a family is weak evidence.

### Step 3: final comparison on the test set, with fresh seeds

Run each chosen configuration with ten seeds that were not used for tuning, and compare dropout with each baseline by paired differences.

```python
test = {f: run_seeds(c, data, range(100, 110)) for f, c in best.items()}
for f, x in test.items():
    s = summarize(x)
    print(f"{f:8s} test acc {s['mean']:.4f}  std {s['std']:.4f}  95% CI [{s['ci_low']:.4f}, {s['ci_high']:.4f}]")
cmp = {o: paired_comparison(test["dropout"], test[o]) for o in ("none", "l2")}
for o, r in cmp.items():
    print(f"dropout - {o:4s}: mean diff {r['mean_diff']:+.4f}  95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  "
          f"p = {r['p_value']:.4f}  dropout wins {r['wins']}/{r['n']}")
```

```text
none     test acc 0.9494  std 0.0029  95% CI [0.9473, 0.9514]
l2       test acc 0.9509  std 0.0027  95% CI [0.9490, 0.9528]
dropout  test acc 0.9570  std 0.0034  95% CI [0.9546, 0.9595]
dropout - none: mean diff +0.0076  95% CI [+0.0045, +0.0108]  p = 0.0004  dropout wins 9/10
dropout - l2  : mean diff +0.0061  95% CI [+0.0032, +0.0090]  p = 0.0010  dropout wins 8/10
```

Dropout is about 0.8 points above no regularisation and 0.6 points above weight decay, with intervals that exclude zero and a win on 9 and 8 of 10 seeds. The differences are small in absolute terms, which is typical on an easy dataset, and they are an average over training randomness on one data split with a test set of 719 images. One test image is worth 0.14 points, so a 0.8-point gain is about six images. Two cautions follow. First, these 10 runs share one test set, so the interval says nothing about a different sample of test data; Step 6 repeats the comparison on other splits. Second, the p-value tests the hypothesis that the mean paired difference is zero, assuming the differences are roughly normal; with ten seeds, treat it as a rough guide and rely on the interval and the win count.

**Disclosure about this protocol.** Our first version used three seeds in Step 2. With three seeds the validation scores of "dropout 0.5" and "dropout 0.5 with input dropout 0.2" were 0.9478 and 0.9489, so the input-dropout variant won by a tenth of a point, far inside the noise. We then raised the number of tuning seeds to five. That change was made after seeing a test result, which is a way the final numbers can be slightly optimistic for dropout; the code below shows what the three-seed selection would have chosen and what it would have scored:

```python
best3 = max(grid["dropout"], key=lambda c: val[c][:3].mean())
alt = run_seeds(best3, data, range(100, 110))
print("three-seed choice:", (best3.drop_hidden, best3.drop_input),
      f"test acc {alt.mean():.4f} +- {alt.std(ddof=1):.4f}")
print("five-seed choice: ", (best["dropout"].drop_hidden, best["dropout"].drop_input),
      f"test acc {test['dropout'].mean():.4f} +- {test['dropout'].std(ddof=1):.4f}")
```

```text
three-seed choice: (0.5, 0.2) test acc 0.9449 +- 0.0080
five-seed choice:  (0.5, 0.0) test acc 0.9570 +- 0.0034
```

The three-seed choice scores about 0.945, below the baseline's 0.949, and its seed-to-seed spread is more than twice as large. So the conclusion "dropout helps here" is supported for the sensibly tuned configuration and not supported for a configuration that adds input dropout on 8 by 8 images, where every pixel carries information. Report this sensitivity, not just the favourable row.

### Step 4: how does the drop rate matter (C3)?

The validation scores of Step 2 already trace the retention curve, so no new runs are needed:

```python
for c in [base] + grid["dropout"][:3]:
    v = val[c]
    print(f"drop rate {c.drop_hidden:.1f} (retain {1 - c.drop_hidden:.1f}): validation acc {v.mean():.4f} +- {v.std(ddof=1):.4f}")
```

```text
drop rate 0.0 (retain 1.0): validation acc 0.9333 +- 0.0024
drop rate 0.2 (retain 0.8): validation acc 0.9393 +- 0.0101
drop rate 0.5 (retain 0.5): validation acc 0.9460 +- 0.0060
drop rate 0.7 (retain 0.3): validation acc 0.9433 +- 0.0053
```

Accuracy rises from no dropout to 0.5, then slips at 0.7: the shape the paper describes, but the differences between 0.2, 0.5 and 0.7 are comparable with the seed-to-seed spread, so with five seeds we can only say that a moderate rate was best and that no extreme rate was tested. We did not test rates above 0.7.

### Step 5: does weight scaling approximate averaging thinned networks (C4)?

Take a trained dropout network and compare its single-network prediction (dropout off, which equals the paper's weight scaling) with the average of the predicted probabilities of k randomly thinned networks, for growing k:

```python
model = train_model(best["dropout"], data, 0)
Xt, yt = data["test"]
det = deterministic_probs(model, Xt)
for k in (1, 5, 20, 100):
    p = mc_dropout_probs(model, Xt, k)
    agree = float((p.argmax(1) == det.argmax(1)).float().mean())
    gap = float((p - det).abs().mean())
    print(f"{k:3d} thinned networks: same prediction on {agree:.3f} of test images, mean |probability difference| {gap:.4f}")
```

```text
  1 thinned networks: same prediction on 0.955 of test images, mean |probability difference| 0.0115
  5 thinned networks: same prediction on 0.983 of test images, mean |probability difference| 0.0089
 20 thinned networks: same prediction on 0.994 of test images, mean |probability difference| 0.0087
100 thinned networks: same prediction on 1.000 of test images, mean |probability difference| 0.0083
```

With 100 samples the averaged ensemble and the scaled network make the same prediction on every test image. Their probabilities still differ by about 0.008 on average, and that gap shrinks only slowly and levels off: the scaled network is an approximation, not the exact ensemble mean, and the two aggregate in different ways. So C4 holds for predictions, with the caveat that probabilities are close but not identical.

### Step 6: repeat on other data splits

The paired comparison of Step 3 used one split. Here we make six new splits (different train, validation and test images), train the chosen dropout and baseline configurations once on each, and look at the differences:

```python
diffs = []
for s in range(1, 7):
    d = make_split(s)
    diffs.append(run(best["dropout"], d, 0)["test_acc"] - run(best["none"], d, 0)["test_acc"])
print("dropout minus none, per split:", np.round(diffs, 4))
print({k: round(v, 4) for k, v in summarize(np.array(diffs)).items()})
```

```text
dropout minus none, per split: [0.0111 0.0209 0.007  0.0125 0.007  0.0028]
{'n': 6, 'mean': 0.0102, 'std': 0.0063, 'ci_low': 0.0036, 'ci_high': 0.0168}
```

On all six splits dropout is ahead, by about one point on average, and the interval excludes zero. This takes data-sampling variance into account in a way Step 3 could not. The hyperparameters were tuned on split 0 only; reusing them on other splits is a deliberate simplification.

### Step 7: write the report

A reproduction report states each claim, the evidence, and every deviation. The class `ReproductionReport` renders it; the verdicts are computed from the numbers above.

```python
verdict = lambda r: "supported" if r["ci_low"] > 0 else "not supported"
d_split = summarize(np.array(diffs))
report = ReproductionReport(
    "Srivastava et al. (2014), Dropout",
    claims=["C1 dropout beats no regularisation", "C2 dropout beats tuned weight decay",
            "C3 a moderate drop rate is best", "C4 weight scaling approximates thinned-network averaging"])
c1, c2 = cmp["none"], cmp["l2"]
report.results = {
    report.claims[0]: f"{verdict(c1)}: {100 * c1['mean_diff']:+.2f} points, 95% CI [{100 * c1['ci_low']:+.2f}, {100 * c1['ci_high']:+.2f}], 10 seeds; "
                      f"{100 * d_split['mean']:+.2f} points over 6 splits"
                      + ("; not supported under the originally planned 3-seed selection" if alt.mean() <= test["none"].mean() else ""),
    report.claims[1]: f"{verdict(c2)}: {100 * c2['mean_diff']:+.2f} points, 95% CI [{100 * c2['ci_low']:+.2f}, {100 * c2['ci_high']:+.2f}], 10 seeds",
    report.claims[2]: "weakly supported: best validation accuracy at drop rate 0.5, but neighbouring rates are within seed noise; rates above 0.7 untested",
    report.claims[3]: "supported for predictions (100 samples: identical argmax), not for probabilities (mean gap about 0.008)",
}
report.deviations = [
    Deviation("data", "MNIST and other datasets, larger images", "scikit-learn digits, 8x8 pixels, 400 training images",
              "CPU and offline", "smaller absolute gains; input dropout hurts low-resolution images"),
    Deviation("network", "larger networks, longer training", "2 x 256 hidden units, 50 epochs", "CPU budget", "weaker overfitting than in a very wide network"),
    Deviation("training tricks", "dropout combined with other tricks such as max-norm", "plain SGD with momentum, no max-norm", "isolate dropout", "may understate the best achievable gain"),
    Deviation("tuning", "paper's own protocol", "small grid, 4 configurations for each of L2 and dropout, 5 seeds on a validation set", "fair comparison", "baselines are tuned, which makes C2 stricter"),
    Deviation("tuning seeds", "planned 3", "5", "changed after seeing a test result", "optimistic for dropout; the 3-seed choice scores lower than no regularisation"),
    Deviation("test-time rule", "scale weights by p", "inverted dropout (rescale during training)", "framework default", "equivalent: both make a unit's expected training-time input equal its test-time input; the trained weights differ by a factor p"),
]
print(report.to_markdown())
```

```text
# Reproduction of Srivastava et al. (2014), Dropout

## Claims and outcomes

- **C1 dropout beats no regularisation**: supported: +0.76 points, 95% CI [+0.45, +1.08], 10 seeds; +1.02 points over 6 splits; not supported under the originally planned 3-seed selection
- **C2 dropout beats tuned weight decay**: supported: +0.61 points, 95% CI [+0.32, +0.90], 10 seeds
- **C3 a moderate drop rate is best**: weakly supported: best validation accuracy at drop rate 0.5, but neighbouring rates are within seed noise; rates above 0.7 untested
- **C4 weight scaling approximates thinned-network averaging**: supported for predictions (100 samples: identical argmax), not for probabilities (mean gap about 0.008)

## Deviations from the paper

| Item | Paper | Ours | Why | Expected effect |
| --- | --- | --- | --- | --- |
| data | MNIST and other datasets, larger images | scikit-learn digits, 8x8 pixels, 400 training images | CPU and offline | smaller absolute gains; input dropout hurts low-resolution images |
| network | larger networks, longer training | 2 x 256 hidden units, 50 epochs | CPU budget | weaker overfitting than in a very wide network |
| training tricks | dropout combined with other tricks such as max-norm | plain SGD with momentum, no max-norm | isolate dropout | may understate the best achievable gain |
| tuning | paper's own protocol | small grid, 4 configurations for each of L2 and dropout, 5 seeds on a validation set | fair comparison | baselines are tuned, which makes C2 stricter |
| tuning seeds | planned 3 | 5 | changed after seeing a test result | optimistic for dropout; the 3-seed choice scores lower than no regularisation |
| test-time rule | scale weights by p | inverted dropout (rescale during training) | framework default | equivalent: both make a unit's expected training-time input equal its test-time input; the trained weights differ by a factor p |
```

## Use it

Check our interval code against SciPy's: the paired t-interval against `ttest_rel(...).confidence_interval`, and our t-interval for a mean against `scipy.stats.t.interval`:

```python
from scipy import stats

ref = stats.ttest_rel(test["dropout"], test["none"]).confidence_interval(0.95)
print("paired t interval, ours  :", round(cmp["none"]["ci_low"], 5), round(cmp["none"]["ci_high"], 5))
print("paired t interval, scipy :", round(float(ref.low), 5), round(float(ref.high), 5))
x = test["none"]
lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
s = summarize(x)
print("mean CI, ours :", round(s["ci_low"], 5), round(s["ci_high"], 5))
print("mean CI, scipy:", round(float(lo), 5), round(float(hi), 5))
```

```text
paired t interval, ours  : 0.00446 0.01084
paired t interval, scipy : 0.00446 0.01084
mean CI, ours : 0.94732 0.95143
mean CI, scipy: 0.94732 0.95143
```

Both pairs of intervals are identical. We use the t-interval because with 6 to 10 seeds a percentile bootstrap interval is too narrow: for the six split differences of Step 6 it would give [0.0063, 0.0148] against the t-interval [0.0036, 0.0168].

## Common mistakes

- **Deciding what counts after seeing the results.** Write the claims and the success criterion first. Any change to the protocol after you have seen results is a fork in the analysis, so disclose it, as Step 3 does.
- **Comparing a tuned method with an untuned baseline.** Give every method the same tuning budget and tune on validation data, not on the test set.
- **One seed.** A single run cannot distinguish a real gain from run-to-run noise. Use at least five to ten seeds, report the spread, and compare with paired differences.
- **Reporting only the favourable configuration.** Say what other reasonable choices would have shown, as in the three-seed check.
- **Treating a different dataset as a failure, or a success, of the paper.** A deviation changes what your result means. A gain on digits supports the *claim*, not the paper's *numbers*.
- **Ignoring non-seed variance.** The test set and the data split vary too. Repeat the comparison on several splits where you can.

## Summary

- Reproduction comes in levels: re-run, re-implement, generalise. Say which one you did.
- Write hypotheses, metrics, the protocol and the success criterion before running; disclose every change made afterwards.
- Give every method the same tuning budget on validation data, then evaluate once on the test set with fresh seeds.
- Report mean, standard deviation and interval over seeds, compare conditions with paired differences, and repeat on other data splits to cover data-sampling variance.
- Keep a deviation log: paper setup, your setup, why, and the expected effect on the result.
- A small gain (here about one point) can be real and still be less than the noise you would see by changing the tuning protocol; the report should say both.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. R. (2012). Improving neural networks by preventing co-adaptation of feature detectors. arXiv:1207.0580. https://arxiv.org/abs/1207.0580
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. (2014). Dropout: a simple way to prevent neural networks from overfitting. Journal of Machine Learning Research 15(56), 1929-1958. https://jmlr.org/papers/v15/srivastava14a.html
- Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A., d'Alché-Buc, F., Fox, E., Larochelle, H. (2021). Improving reproducibility in machine learning research (a report from the NeurIPS 2019 reproducibility program). Journal of Machine Learning Research 22(164), 1-20.
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., Meger, D. (2018). Deep reinforcement learning that matters. AAAI 2018. https://arxiv.org/abs/1709.06560
- Bouthillier, X., et al. (2021). Accounting for variance in machine learning benchmarks. MLSys 2021. https://arxiv.org/abs/2103.03098
- Dodge, J., Gururangan, S., Card, D., Schwartz, R., Smith, N. A. (2019). Show your work: improved reporting of experimental results. EMNLP 2019. https://arxiv.org/abs/1909.03004
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2), 65-70.
