# 15.21 ML design patterns: training and reproducibility

> Track: **Deep** · Time: ~100 min · Prerequisites: [15.15 ML design patterns](../15-ml-design-patterns/README.md), [8.10 Regularization for deep nets](../../08-deep-learning-core/10-regularization-for-deep-nets/README.md), [15.10 Stream processing](../10-stream-processing/README.md)
>
> You will be able to: decide when overfitting a deterministic function is the right goal and when it fails, run and resume training in examples instead of epochs, warm-start from a good checkpoint, check a hash-split key and sample repeatably, bridge an old categorical schema to a new one, and score a stream against windowed statistics without a numerically unsafe variance.

**Origin.** These are patterns of Lakshmanan, Robinson and Munn, *Machine Learning Design Patterns* (2020): Useful Overfitting, Checkpoints, Repeatable Splitting, Bridged Schema and Windowed Inference. The numerical pieces have their own sources. The online variance update is [Welford (1962)](#references) and its merge rule [Chan, Golub and LeVeque (1983)](#references). Networks trained on an equation's residual are [Raissi, Perdikaris and Karniadakis (2019)](#references), with the Deep Galerkin method of [Sirignano and Spiliopoulos (2018)](#references) as a variant for high dimensions. The code, data and examples are this book's own.

## Why this matters

Reproducibility is more than a random seed. A nightly job crashes after eight hours. A new payment system renames the category your model was trained on. A hash split that looked fine puts almost all sampled rows in training. A "mean of the last two hours" feature drifts into nonsense when computed in floating point from running sums. Each of these has a standard repair, and each repair has a way to be applied wrongly. This chapter, a sequel to [15.15](../15-ml-design-patterns/README.md), builds the repairs and breaks each one on purpose once.

## Intuition

```mermaid
flowchart LR
    S[Simulator or equation<br/>deterministic] -->|Useful Overfitting| M[Fast surrogate]
    L[Long training run] -->|Checkpoints, virtual epochs| W[Resume, warm start]
    D[Data and splits] -->|Repeatable Splitting| R[Stable splits and samples]
    O[Old data, old schema] -->|Bridged Schema| N[Old rows usable in the new schema]
    T[Stream] -->|Windowed Inference| F[Features from window state]
```

| # | Pattern | Problem it solves | Built in |
| --- | --- | --- | --- |
| 11 | Useful Overfitting | a deterministic function that is slow to evaluate, and you only ever query points like the training points | steps 1 to 4 |
| 12 | Checkpoints | lost progress; a run tied to the data size; the wrong epoch kept | steps 5 to 7 |
| 22 | Repeatable Splitting | splits and samples that must not change when rows are added | steps 8 and 9 |
| 23 | Bridged Schema | old rows recorded with a category set that has since changed | steps 10 and 11 |
| 24 | Windowed Inference | features that are statistics over a recent window of a stream | step 12 |

## The idea, precisely

**Why overfitting can be the goal.** A network trained on a sample minimises the empirical risk. Generalisation matters because the queries are new points. When every query is in the training set (a full grid of a finite input space, or inputs rounded onto the grid), the training error *is* the test error, and driving it to zero is correct. The cost of the pattern shows up as soon as the queries leave the set: in between grid points the error is only as small as the function is smooth, and a chaotic function (nearby inputs go to far-apart outputs) is not.

**Sensitivity.** Iterate a map f and the separation of two nearby starting points grows like `e^(λn)`, where λ is the average of `ln |f′(x)|` along an orbit (the Lyapunov exponent). For the logistic map `f(x) = r x (1 − x)` with a stable fixed point x* = 1 − 1/r we have `f′(x*) = 2 − r`, which is −0.8 at r = 2.8: every step shrinks errors by 0.8. At r = 3.9 the exponent is positive (step 2 measures it), so the 20th iterate needs the input to be known about `e^(20 λ)` times more precisely than the output.

**Virtual epochs.** If a run is `N` examples long and checkpoints come every `C` examples, the number of checkpoints is `⌊N / C⌋` and the number of steps is `⌈N / B⌉` for batch size B. Neither depends on the number of rows in the data set.

**Hash sampling.** For integer hashes h that behave like uniform random integers, `h % m` is uniform on {0, …, m − 1}. Two conditions `h % a` and `h % b` are independent only when a and b are coprime (Chinese remainder theorem); `70` and `10` share the factor 10, so `h % 70 == 0` forces `h % 10 == 0`. A single modulus avoids the problem: with `m = 700`, the sampled rows are the residues {0, 70, …, 630} (10 values, 1 row in 70), and "train" is `h % 700 < 560`, which is 8 of those 10.

**Bridging.** Let the old value `card` mean "debit or credit". Estimate `P(debit | card-like)` and `P(credit | card-like)` from the new data. Replace each old row by the vector of those probabilities (static), or by one draw from them (probabilistic). In expectation over many rows the two give the same average vector, which is why they are interchangeable for models that are linear in the encoded columns.

**Welford and the cancellation of sums.** Mean and variance can be computed from three running sums, n, Σx and Σx², as `Σx²/n − (Σx/n)²`. In floating point each term carries a relative error near 2⁻⁵³ ≈ 1.1 · 10⁻¹⁶. If the mean is μ and the variance σ², the two terms are both about μ², so their difference carries an absolute error near `10⁻¹⁶ μ²`. At μ = 10⁹ that is about 100, and the true variance of 1 is lost (the result can even be negative). Welford's update works with deviations from the running mean and never forms a large square.

```text
n += 1;  d = x − mean;  mean += d / n;  M2 += d · (x − mean);  variance = M2 / (n − ddof)
merge(A, B): n = nA + nB;  d = meanB − meanA;  mean = meanA + d · nB / n;  M2 = M2A + M2B + d² · nA · nB / n
```

## Build it

The code is in [`src/mlpat_overfit.py`](src/mlpat_overfit.py), [`src/mlpat_ckpt_extra.py`](src/mlpat_ckpt_extra.py), [`src/mlpat_splitkey.py`](src/mlpat_splitkey.py), [`src/mlpat_bridged.py`](src/mlpat_bridged.py) and [`src/mlpat_windowed.py`](src/mlpat_windowed.py).

### Step 1: Useful Overfitting, a simulator on a grid

The simulator is the range of a projectile without air drag, `v² sin(2θ) / g`, for speeds from 5 to 45 m/s and angles from 5 to 85 degrees. We tabulate it on a full 21 × 17 grid, fit a network with no validation set and no early stopping, and measure the error on the grid points and at grid-rounded queries.

```python
import numpy as np, torch
torch.set_num_threads(1)
from mlpat_overfit import (projectile_range, make_grid, fit_to_table, predict_table, logistic_map_after,
                           fit_1d, predict_1d, fit_pinn_decay, eval_u)

grid_x, grid_y = make_grid(21, 17)
table_net = fit_to_table(grid_x, grid_y)
err = np.abs(predict_table(table_net, grid_x) - grid_y)
print(f"{len(grid_y)} grid points, largest range {grid_y.max():.1f} m")
print(f"largest error on the grid {err.max():.2f} m ({100 * err.max() / grid_y.max():.2f}% of the largest range), mean {err.mean():.2f} m")

rng_q = np.random.default_rng(0)
v_q, th_q = rng_q.uniform(5, 45, 300), rng_q.uniform(5, 85, 300)
rounded = np.c_[np.round((v_q - 5) / 2) * 2 + 5, np.round((th_q - 5) / 5) * 5 + 5]        # snap to the grid spacing
off_grid = np.c_[v_q, th_q]
for name, q in [("queries rounded to the grid", rounded), ("queries between grid points", off_grid)]:
    e = np.abs(predict_table(table_net, q) - projectile_range(q[:, 0], q[:, 1]))
    print(f"{name:<28} largest error {e.max():.2f} m, RMS {np.sqrt(np.mean(e ** 2)):.2f} m")
print("parameters of the network:", sum(p.numel() for p in table_net.parameters()), "| numbers in the table:", len(grid_y))
```

Expected output:

```text
357 grid points, largest range 206.4 m
largest error on the grid 0.96 m (0.46% of the largest range), mean 0.11 m
queries rounded to the grid  largest error 0.52 m, RMS 0.13 m
queries between grid points  largest error 0.50 m, RMS 0.12 m
parameters of the network: 8577 | numbers in the table: 357
```

With no validation set and 6,000 full-batch steps, the largest error on the 357 grid points is 0.96 m, 0.46% of the largest range. Rounded queries are grid points, so their error is the grid error. Between grid points the error is about the same (largest 0.50 m on these 300 queries), so the network is also a smooth interpolator here.

A table of 357 numbers was stored in a network of 8,577 parameters. That is the first thing to check before using the pattern at all.

```python
from scipy.interpolate import RegularGridInterpolator

v_axis, th_axis = np.linspace(5, 45, 21), np.linspace(5, 85, 17)
table = grid_y.reshape(21, 17)
lookup = RegularGridInterpolator((v_axis, th_axis), table)
print("lookup at the grid points is exact:", np.allclose(lookup(grid_x), grid_y))
e_lookup = np.abs(lookup(off_grid) - projectile_range(off_grid[:, 0], off_grid[:, 1]))
print(f"linear interpolation between grid points: largest error {e_lookup.max():.2f} m, RMS {np.sqrt(np.mean(e_lookup ** 2)):.2f} m")
```

Expected output:

```text
lookup at the grid points is exact: True
linear interpolation between grid points: largest error 0.62 m, RMS 0.19 m
```

A table of 357 numbers was stored in a network of 8,577 parameters, and the plain lookup is exact on the grid and, with linear interpolation, within 0.62 m between grid points (the network's 0.50 m is slightly better, but not enough to justify it). If the question can be answered by a table, use the table. The pattern pays off when the grid would have too many dimensions to store, or when the simulator output is a whole field and not a number.

### Step 2: when the function is chaotic

The logistic map `x → r x (1 − x)`, iterated 20 times, is a deterministic function of the starting value x₀. At r = 2.8 it settles to a fixed point; at r = 3.9 it is chaotic. A network is trained on 200 equally spaced starting values and tested on 500 random ones. The chaos can be measured: the Lyapunov exponent is the average of `ln |r (1 − 2x)|` along an orbit, the rate at which nearby starting points separate.

```python
grid0 = np.linspace(0.05, 0.95, 200)
off0 = np.random.default_rng(1).uniform(0.05, 0.95, 500)
for r in (2.8, 3.9):
    orbit, x_ = [], 0.3
    for _ in range(5000):
        x_ = r * x_ * (1 - x_)
        orbit.append(np.log(abs(r * (1 - 2 * x_))))
    net_r = fit_1d(grid0, logistic_map_after(grid0, r))
    on = np.sqrt(np.mean((predict_1d(net_r, grid0) - logistic_map_after(grid0, r)) ** 2))
    off = np.sqrt(np.mean((predict_1d(net_r, off0) - logistic_map_after(off0, r)) ** 2))
    print(f"r = {r}: Lyapunov exponent {np.mean(orbit):+.3f} per step, RMSE on grid {on:.4f}, RMSE off grid {off:.4f}")
```

Expected output:

```text
r = 2.8: Lyapunov exponent -0.223 per step, RMSE on grid 0.0017, RMSE off grid 0.0017
r = 3.9: Lyapunov exponent +0.487 per step, RMSE on grid 0.2794, RMSE off grid 0.3295
```

At r = 2.8 the exponent is negative (−0.223 per step, close to ln 0.8 = −0.223, the value of ln |2 − r|): errors shrink, the function is almost flat, and the network is right on and off the grid (RMSE 0.0017). At r = 3.9 the exponent is positive (+0.487), the 20th iterate oscillates wildly in x₀, 200 grid points cannot even resolve it (RMSE 0.279 on the grid), and off the grid the error is 0.330, 194 times the stable case. A positive Lyapunov exponent is the warning sign that the table does not determine the function between its points.

### Step 3: inputs sampled by Monte Carlo

Often the table is not a grid but a few thousand random runs of a costly simulator. The function is smooth and noise-free, so a bigger network *helps* off the training points; there is no variance to fear, only a lack of capacity or of steps. 400 random runs of the projectile simulator, tested on 2,000 fresh random inputs:

```python
rng_mc = np.random.default_rng(5)
v_mc, th_mc = rng_mc.uniform(5, 45, 400), rng_mc.uniform(5, 85, 400)
x_mc = np.c_[v_mc, th_mc]
v_te, th_te = rng_mc.uniform(5, 45, 2000), rng_mc.uniform(5, 85, 2000)
x_te_mc = np.c_[v_te, th_te]
print("hidden units  test RMSE (m)  test RMSE with weight decay 1e-5")
for h in (4, 8, 16, 32, 64):
    row = []
    for wd in (0.0, 1e-5):
        net_h = fit_to_table(x_mc, projectile_range(v_mc, th_mc), hidden=h, steps=2000, weight_decay=wd)
        row.append(np.sqrt(np.mean((predict_table(net_h, x_te_mc) - projectile_range(v_te, th_te)) ** 2)))
    print(f"{h:>12}  {row[0]:13.2f}  {row[1]:30.2f}")
```

Expected output:

```text
hidden units  test RMSE (m)  test RMSE with weight decay 1e-5
           4           2.36                            2.38
           8           1.31                            1.41
          16           0.86                            0.99
          32           0.80                            0.89
          64           0.52                            0.77
```

The error falls steadily as the network grows, from 2.36 m with 4 hidden units to 0.52 m with 64, and a small weight decay does not help: the function has no noise, so there is nothing to regularise away. This is the opposite of an ordinary generalisation problem, where more capacity eventually hurts. The remaining error is optimisation and capacity, not variance.

### Step 4: solving an equation without a mesh

A physics-informed network learns the solution of an equation from the equation itself ([Raissi, Perdikaris and Karniadakis 2019](#references)). Take `u′(t) = −u(t)` with `u(0) = 1`, whose solution is `e^(−t)`. The network u(t) is trained on the *residual* `u′ + u` at 40 collocation points in [0, 2] (the derivative comes from autograd) and on the initial condition. No solution values are used.

```python
pinn = fit_pinn_decay(t_max=2.0)
t_in = np.linspace(0, 2, 201)
t_out = np.array([2.5, 3.0, 4.0, 5.0])
print(f"largest error inside the trained interval [0, 2]: {np.abs(eval_u(pinn, t_in) - np.exp(-t_in)).max():.5f}")
print("   t   network   exact e^-t")
for tt, uu in zip(t_out, eval_u(pinn, t_out)):
    print(f"{tt:4.1f}  {uu:+8.4f}  {np.exp(-tt):9.4f}")
```

Expected output:

```text
largest error inside the trained interval [0, 2]: 0.00016
   t   network   exact e^-t
 2.5   +0.0811     0.0821
 3.0   +0.0467     0.0498
 4.0   +0.0087     0.0183
 5.0   -0.0102     0.0067
```

Inside [0, 2], where the equation was enforced, the network matches e^(−t) to 0.00016. Outside it, the error grows: 0.0010 at t = 2.5, 0.0031 at 3, 0.0096 at 4, and the network even goes negative at t = 5 (−0.0102 against 0.0067). Nothing in the loss constrains the network where there are no collocation points, so this pattern is for a bounded domain you can sample, not for extrapolation. The Deep Galerkin method samples collocation points at random in each step so that high-dimensional domains can be covered without a mesh.

### Step 5: Checkpoints, virtual epochs

Counting a run in passes over the data ties its length and its checkpoints to the data size: add data and training takes longer, change the batch size and the checkpoint rhythm shifts. A **virtual epoch** is a fixed number of *examples*. The loop below draws batches until `total_examples` have been seen (wrapping over a shuffled order) and checkpoints each time the count passes a multiple of `ckpt_every`.

```python
from mlpat_ckpt_extra import virtual_epoch_loop

print("rows in data  batch   examples seen   steps   checkpoints")
for n_rows in (1000, 50000):
    for batch in (32, 128, 333):
        seen, steps, ckpts = virtual_epoch_loop(n_rows, total_examples=100_000, ckpt_every=10_000, batch_size=batch)
        print(f"{n_rows:>12}  {batch:>5}  {seen:>14}  {steps:>6}  {ckpts:>11}")
```

Expected output:

```text
rows in data  batch   examples seen   steps   checkpoints
        1000     32          100000    3125           10
        1000    128          100000     782           10
        1000    333          100000     301           10
       50000     32          100000    3125           10
       50000    128          100000     782           10
       50000    333          100000     301           10
```

Every run sees exactly 100,000 examples and writes exactly 10 checkpoints, whatever the data size (1,000 or 50,000 rows) and the batch size (32, 128 or 333). Only the number of steps changes, as 100,000 / batch. A caution on the last batch: with a batch of 333, the final batch holds the remaining examples, so the total stays exact.

### Step 6: fine-tuning from an earlier checkpoint

A two-class problem whose decision direction rotates by 35 degrees between "old" and "new" data. The old model is a deliberately over-sized network trained on only 150 rows for 400 full-batch epochs, with a checkpoint every 10 epochs, so that it overfits. New data are scarce: 60 rows. We compare three starting points and give each the same budget (60 steps, learning rate 0.001): the best old checkpoint (lowest validation loss on old data), the final overfit one, and a network initialised from scratch. Accuracy is on 3,000 new test rows, mean of 8 repetitions.

```python
import copy
from mlpat_ckpt_extra import (make_drift_task, train_with_checkpoints, best_checkpoint, fine_tune, small_net, accuracy)

x_old, y_old = make_drift_task(150, 0, seed=0)
x_oval, y_oval = make_drift_task(2000, 0, seed=1)
saved, final_net = train_with_checkpoints(x_old, y_old, x_oval, y_oval, epochs=400, every=10, weight_decay=0.0)
best_epoch, best_loss, best_net = best_checkpoint(saved)
print("validation loss every 80 epochs:", [round(s[1], 2) for s in saved[7::8]])
print(f"best checkpoint: epoch {best_epoch}, validation loss {best_loss:.3f}; final (epoch 400) validation loss {saved[-1][1]:.3f}")

scores = {"best old checkpoint": [], "final old checkpoint": [], "from scratch": [], "best old, no fine-tuning": []}
for s in range(8):
    x_new, y_new = make_drift_task(60, 35, seed=100 + s)
    x_new_te, y_new_te = make_drift_task(3000, 35, seed=200 + s)
    scores["best old checkpoint"].append(accuracy(fine_tune(best_net, x_new, y_new, 60, 1e-3), x_new_te, y_new_te))
    scores["final old checkpoint"].append(accuracy(fine_tune(final_net, x_new, y_new, 60, 1e-3), x_new_te, y_new_te))
    torch.manual_seed(s)
    scores["from scratch"].append(accuracy(fine_tune(small_net(), x_new, y_new, 60, 1e-3), x_new_te, y_new_te))
    scores["best old, no fine-tuning"].append(accuracy(best_net, x_new_te, y_new_te))
for k, v in scores.items():
    print(f"{k:<26} accuracy on the new regime {np.mean(v):.3f}")
```

Expected output:

```text
validation loss every 80 epochs: [1.19, 1.97, 2.27, 2.46, 2.6]
best checkpoint: epoch 20, validation loss 0.462; final (epoch 400) validation loss 2.597
best old checkpoint        accuracy on the new regime 0.795
final old checkpoint       accuracy on the new regime 0.753
from scratch               accuracy on the new regime 0.788
best old, no fine-tuning   accuracy on the new regime 0.729
```

The old network overfits quickly: validation loss on old data is lowest at epoch 20 (0.462) and has risen to 2.597 by epoch 400. On the new, rotated problem, fine-tuning from the best checkpoint reaches 0.795 accuracy, slightly above a network trained from scratch for the same 60 steps (0.788), and well above the overfit final checkpoint (0.753), which is *worse than starting from nothing*. With no fine-tuning the best old model scores 0.729. A warm start is not a magic gain with 60 new rows; its main message is to avoid the overfit endpoint, and to keep the earlier checkpoints that make that choice possible.

### Step 7: choosing a checkpoint after training, and the well-behaved loop

With a weight penalty the validation curve is far flatter, which makes the choice of epoch less critical. The same run with `weight_decay = 0.01`:

```python
saved_l2, final_l2 = train_with_checkpoints(x_old, y_old, x_oval, y_oval, epochs=400, every=10, weight_decay=1e-2)
ep2, loss2, _ = best_checkpoint(saved_l2)
print("validation loss every 80 epochs with L2:", [round(s[1], 2) for s in saved_l2[7::8]])
print(f"best checkpoint: epoch {ep2}, validation loss {loss2:.3f}; final validation loss {saved_l2[-1][1]:.3f}")
print(f"gap between final and best: without L2 {saved[-1][1] - best_loss:.3f}, with L2 {saved_l2[-1][1] - loss2:.3f}")
```

Expected output:

```text
validation loss every 80 epochs with L2: [0.54, 0.59, 0.61, 0.61, 0.61]
best checkpoint: epoch 20, validation loss 0.418; final validation loss 0.615
gap between final and best: without L2 2.135, with L2 0.197
```

With weight decay the curve is nearly flat after the minimum: the gap between the final and the best validation loss shrinks from 2.135 to 0.197, so the final checkpoint is a safe choice. Keep several checkpoints anyway. Validation curves of large networks trained on noisy labels can fall a second time after rising (epoch-wise double descent, [Nakkiran et al. 2020](#references)), so stopping at the first rise can miss a better epoch, and training past the first minimum while saving checkpoints costs only disk space. If you tune hyperparameters and pick the epoch with the same validation set, hold out a second split for the final estimate, since both choices fit the first one.

### Step 8: checking a split key

A split by `hash(key) % 10` is only as good as the key. `check_split_key` measures three things: how many distinct key values there are (at least three times the modulus, or the buckets are lumpy), whether the key is among the model's inputs (it must not be), and the two-sample KS statistic of the label between each pair of splits (0 means the same distribution).

```python
import pandas as pd
from mlpat_splitkey import (check_split_key, split_by_key, whole_row_split, key_hash,
                            naive_sample_then_split, repeatable_sample_split)

rng_df = np.random.default_rng(0)
visits = pd.DataFrame({"patient": [f"p{i % 500}" for i in range(5000)], "age": rng_df.integers(20, 80, 5000)})
visits["outcome"] = rng_df.normal(0, 1, 5000)
print("good key:", check_split_key(visits, "patient", "outcome", modulus=10, features=["age"]))
visits["site"] = [f"s{i % 12}" for i in range(5000)]
print("12 sites with modulus 10:", check_split_key(visits, "site", "outcome", modulus=10, features=["site", "age"])["enough_distinct"],
      "(12 < 30 distinct values, the split would be lumpy)")
parts = split_by_key(visits, "patient")
print("all rows of a patient share one split:", bool((visits.assign(s=parts).groupby("patient")["s"].nunique() == 1).all()))
print("split sizes:", parts.value_counts().to_dict())
```

Expected output:

```text
good key: {'distinct': 500, 'enough_distinct': True, 'key_in_features': False, 'ks': {'train-val': 0.03340463763155643, 'train-test': 0.04979321753515298, 'val-test': 0.057648099027409305}}
12 sites with modulus 10: False (12 < 30 distinct values, the split would be lumpy)
all rows of a patient share one split: True
split sizes: {'train': 4030, 'val': 580, 'test': 390}
```

The patient key has 500 distinct values, 50 per bucket, is not a feature, and the label's KS statistics between splits are 0.03 to 0.06 (small). A "site" key with 12 values fails the distinct-value rule: with a modulus of 10 each bucket would hold only one or two sites, so the shares of rows can be far from 80/10/10. (Even the patient split gives 4,030 / 580 / 390 rows, not 4,000 / 500 / 500, because 500 keys is a small number to hash.) The patient split keeps all rows of a patient together.

Two more forms of the key. Hashing the *whole row* sends exact duplicates to the same split, and a key made of several columns is joined with a separator that cannot appear in a value:

```python
dups = pd.DataFrame({"a": ["x", "y", "x", "z", "y"] * 400, "b": [1, 2, 1, 3, 2] * 400})
sp = whole_row_split(dups)
print("duplicates of one row all in one split:", bool(dups.assign(s=sp).groupby(["a", "b"])["s"].nunique().eq(1).all()))
pairs = pd.DataFrame({"first": ["ab", "a"], "second": ["c", "bc"]})
print("('ab','c') and ('a','bc') hash differently:", key_hash("ab\x1fc") != key_hash("a\x1fbc"), "| plain concatenation would give",
      "abc == abc:", "ab" + "c" == "a" + "bc")
print("multi-column key split:", split_by_key(pairs, ["first", "second"]).tolist())
```

Expected output:

```text
duplicates of one row all in one split: True
('ab','c') and ('a','bc') hash differently: True | plain concatenation would give abc == abc: True
multi-column key split: ['val', 'train']
```

Exact duplicate rows go to one split, so a copy of a training row cannot leak into the test set. The separator matters: without one, ("ab", "c") and ("a", "bc") concatenate to the same string "abc" and collide.

### Step 9: repeatable sampling

To work on 1 row in 70 and split that sample 80 / 10 / 10 you need *one* hash and two tests that cannot interfere. The tempting version tests `h % 70 == 0` and then `h % 10 < 8`. Every number divisible by 70 is divisible by 10, so `h % 10` is always 0 for the sampled rows and all of them are "train".

```python
ids = [f"row{i}" for i in range(200_000)]
kept_bad, train_bad = naive_sample_then_split(ids)
kept, train = repeatable_sample_split(ids)
print(f"naive: sampled {len(kept_bad)}, training share {len(train_bad) / len(kept_bad):.3f}")
print(f"one modulus (h % 700 < 560): sampled {len(kept)}, training share {len(train) / len(kept):.3f}")
more = ids + [f"row{i}" for i in range(200_000, 260_000)]
kept2, train2 = repeatable_sample_split(more)
print("rows already sampled and assigned stay so when 60,000 rows are added:", set(kept) <= set(kept2) and set(train) <= set(train2))
```

Expected output:

```text
naive: sampled 2835, training share 1.000
one modulus (h % 700 < 560): sampled 2835, training share 0.807
rows already sampled and assigned stay so when 60,000 rows are added: True
```

The naive version puts all 2,835 sampled rows in training (training share 1.000), the correct one 80.7% (a binomial count around 0.8). Adding 60,000 rows later changes nothing already decided: hash-based assignment depends on the row's key alone.

### Step 10: Bridged Schema

The payment type used to be recorded as `cash` or `card`. The new system records `cash`, `gift`, `debit` or `credit`. We have 3,000 old rows and very few new ones. The target is the tip as a share of the fare, a linear function of the fare plus a payment effect (cash −0.04, gift 0, debit +0.02, credit +0.06), noise sd 0.01. Old rows of `card` stand for debit or credit. The **static bridge** gives them a fractional vector with the new data's own debit-to-credit frequencies. The **probabilistic bridge** draws one new category per old row from the same frequencies.

```python
from mlpat_bridged import (make_trips, static_bridge_vector, to_matrix_static, to_matrix_probabilistic, to_matrix_union,
                           fit_linear, rmse, NEW_CATS)

reference_new = make_trips(20000, "new", seed=9)
bridge = static_bridge_vector(reference_new["payment"])
print("categories:", NEW_CATS, "| static vector for an old 'card':", bridge.round(3))
old_big = make_trips(20000, "old", seed=3)
card_rows = old_big["payment"] == "card"
print("mean of the probabilistic rows over 20,000 old trips:", to_matrix_probabilistic(old_big, bridge, 0)[card_rows.to_numpy()][:, 1:].mean(axis=0).round(3))

test_trips = make_trips(4000, "new", seed=2)
Xt_b, Xt_u, yt_b = to_matrix_static(test_trips, bridge), to_matrix_union(test_trips), test_trips["tip"].to_numpy()
res = {"new data only": [], "bridged, static": [], "bridged, probabilistic": [], "union schema": [], "old model (collapsed)": []}
for s in range(30):
    new_s, old_s = make_trips(10, "new", 100 + s), make_trips(3000, "old", 200 + s)
    Y = np.r_[old_s["tip"], new_s["tip"]]
    res["new data only"].append(rmse(fit_linear(to_matrix_static(new_s, bridge), new_s["tip"]), Xt_b, yt_b))
    res["bridged, static"].append(rmse(fit_linear(np.vstack([to_matrix_static(old_s, bridge), to_matrix_static(new_s, bridge)]), Y), Xt_b, yt_b))
    res["bridged, probabilistic"].append(rmse(fit_linear(np.vstack([to_matrix_probabilistic(old_s, bridge, s), to_matrix_static(new_s, bridge)]), Y), Xt_b, yt_b))
    res["union schema"].append(rmse(fit_linear(np.vstack([to_matrix_union(old_s), to_matrix_union(new_s)]), Y), Xt_u, yt_b))
    collapsed = test_trips.assign(payment=test_trips["payment"].replace({"debit": "card", "credit": "card", "gift": "card"}))
    res["old model (collapsed)"].append(rmse(fit_linear(to_matrix_union(old_s), old_s["tip"]), to_matrix_union(collapsed), yt_b))
print("RMSE of the tip share on 4,000 new trips, 10 new training rows, mean of 30 repetitions (noise floor 0.010):")
for k, v in res.items():
    print(f"  {k:<24} {np.mean(v):.4f}")
```

Expected output:

```text
categories: ['cash', 'gift', 'debit', 'credit'] | static vector for an old 'card': [0.    0.    0.414 0.586]
mean of the probabilistic rows over 20,000 old trips: [0.    0.    0.414 0.586]
RMSE of the tip share on 4,000 new trips, 10 new training rows, mean of 30 repetitions (noise floor 0.010):
  new data only            0.0132
  bridged, static          0.0114
  bridged, probabilistic   0.0189
  union schema             0.0124
  old model (collapsed)    0.0235
```

The static vector for an old `card` is (debit 0.414, credit 0.586), the new data's own ratio, and the probabilistic draws average to the same vector. With only 10 new rows, bridging the 3,000 old rows (static) reduces the error from 0.0132 to 0.0114, against a noise floor of 0.0100. The union schema is in between (0.0124): its `card` column is never 1 at serving time, so what the old rows say about debit and credit is never connected to the new columns. The probabilistic version is worse here (0.0189), because a linear model fitted to randomly assigned categories sees mislabelled rows, while the static vector is the expected value of the same assignment. An old model that collapses the new categories back into `card` is worst (0.0235), since it cannot tell gift, debit and credit apart.

### Step 11: how big an evaluation set, and how many old rows

New rows are expensive, so the *evaluation* set is small too, and a metric from a small set moves just because of which rows are in it. For a fixed model, draw 25 random subsets of each size from the new test errors and look at the standard deviation of the RMSE. Then treat the number of bridged old rows as a hyperparameter.

```python
from mlpat_bridged import eval_sd_by_size

new_s, old_s = make_trips(10, "new", 100), make_trips(3000, "old", 200)
model_ref = fit_linear(np.vstack([to_matrix_static(old_s, bridge), to_matrix_static(new_s, bridge)]), np.r_[old_s["tip"], new_s["tip"]])
sq_err = (model_ref.predict(Xt_b) - yt_b) ** 2
sds = eval_sd_by_size(sq_err, [10, 25, 50, 100, 250, 500, 1000, 2000])
prev = None
print("evaluation rows  sd of the RMSE  change from the previous size")
for m, sd in sds.items():
    print(f"{m:>15}  {sd:14.5f}  {'' if prev is None else f'{100 * (sd - prev) / prev:+.0f}%'}")
    prev = sd

print("old rows bridged in   RMSE on new trips (10 new rows, mean of 30)")
for n_old in (0, 100, 300, 1000, 3000):
    vals = []
    for s in range(30):
        new_s = make_trips(10, "new", 100 + s)
        parts_X, parts_y = [to_matrix_static(new_s, bridge)], [new_s["tip"].to_numpy()]
        if n_old:
            old_s = make_trips(n_old, "old", 200 + s)
            parts_X.append(to_matrix_static(old_s, bridge)); parts_y.append(old_s["tip"].to_numpy())
        vals.append(rmse(fit_linear(np.vstack(parts_X), np.concatenate(parts_y)), Xt_b, yt_b))
    print(f"{n_old:>19}   {np.mean(vals):.4f}")
```

Expected output:

```text
evaluation rows  sd of the RMSE  change from the previous size
             10         0.00280  
             25         0.00157  -44%
             50         0.00107  -32%
            100         0.00074  -31%
            250         0.00056  -23%
            500         0.00041  -27%
           1000         0.00022  -45%
           2000         0.00015  -31%
old rows bridged in   RMSE on new trips (10 new rows, mean of 30)
                  0   0.0132
                100   0.0118
                300   0.0116
               1000   0.0113
               3000   0.0114
```

The spread of the metric falls by 23% to 45% each time the evaluation set doubles or grows 2.5 times (the 1/√m law), with no sharp floor, so "where it flattens" is a judgement: choose the size at which the standard deviation (0.0007 at 100 rows) is well below the differences you want to resolve (here about 0.002 between the best two models). In the sweep, the gain from old rows is large for the first 100 (0.0132 to 0.0118), small up to 1,000 (0.0113) and gone after that (0.0114 at 3,000). When old rows are much more numerous than new ones, they can swamp the new regime; weigh them or cap their number and keep the cap that gives the best validation error.

### Step 12: Windowed Inference

A stream of delivery delays, about 2 events a minute for 10 hours, drifting upward over the day. A delay is only "unusual" relative to the recent past, so a score needs the mean and standard deviation of the last 2 hours. Recomputing them for every arriving event would scan the window each time. The pattern splits the work: **every 10 minutes**, one expensive job fits (count, mean, std) over the last 2 hours and stores it in an external state; **every event** is scored against the latest stored state with one subtraction and one division.

```python
import pandas as pd
from mlpat_windowed import (make_delay_stream, window_state, WindowedScorer, BucketedWindow, Welford,
                            naive_variance_from_sums)

stream = make_delay_stream(600, 2.0, seed=0)
scorer = WindowedScorer(width=120.0, step=10.0)
for close in np.arange(120, 600.1, 10):
    scorer.refit(stream, close)
print(f"{len(stream)} events, {len(scorer.state)} stored window states")
ev = stream[stream["t"] > 300].iloc[50]
n_w, mu_w, sd_w = scorer.latest(ev["t"])
print(f"event at t = {ev['t']:.1f} min, delay {ev['delay']:.2f}: scored against the window closed at {max(c for c in scorer.state if c <= ev['t']):.0f} "
      f"(n = {n_w}, mean {mu_w:.2f}, std {sd_w:.2f}) -> z = {scorer.score(ev['t'], ev['delay']):+.2f}")

as_series = stream.set_index(pd.to_timedelta(stream["t"], unit="m"))["delay"]
rolled = as_series.rolling("120min").agg(["count", "mean", "std"])
i = 1000
print("our window at an event time:     ", tuple(round(v, 6) for v in window_state(stream, stream["t"].iloc[i])))
print("pandas rolling('120min'), same:  ", tuple(round(v, 6) for v in rolled.iloc[i].tolist()))
```

Expected output:

```text
1214 events, 49 stored window states
event at t = 327.6 min, delay 11.04: scored against the window closed at 320 (n = 244, mean 14.83, std 4.41) -> z = -0.86
our window at an event time:      (255, 18.542576, 4.886532)
pandas rolling('120min'), same:   (255.0, 18.542576, 4.886532)
```

Each event costs one lookup and one division. The stored state for the window closed at 320 minutes (244 events, mean 14.83, std 4.41) scores the event at t = 327.6, a delay of 11.04, as z = −0.86: the day's drift had pushed the mean up, so this delay is low relative to the recent past. The fitted window state at an event time equals pandas' `rolling("120min")`, count, mean and standard deviation, to six decimals (both use the sample standard deviation, with one degree of freedom less than the count).

The fit step is exact but scans the whole window. To avoid that, keep one Welford accumulator per 10-minute bucket. Welford's update keeps a running count, mean and sum of squared deviations M₂, `d = x − mean; mean += d / n; M₂ += d · (x − mean)`, and two accumulators merge in constant time (the parallel formula of Chan, Golub and LeVeque; [3.4](../../03-probability-and-statistics/04-expectation-variance-covariance/README.md) derives the update and [1.7](../../01-cs-foundations/07-floating-point/README.md) explains the cancellation). The memory is 12 triples, whatever the event rate.

```python
bw = BucketedWindow(120.0, 10.0)
next_close, peak, at_500 = 10.0, 0, None
for t_, x_ in zip(stream["t"], stream["delay"]):
    while t_ > next_close:                       # a 10-minute bucket just closed: read the window and evict old buckets
        stats_now = bw.stats(next_close)
        if next_close == 500.0:
            at_500 = stats_now
        next_close += 10.0
    bw.add(t_, x_)
    peak = max(peak, len(bw.buckets))
print(f"bucketed Welford at t = 500: n {at_500.n}, mean {at_500.mean:.6f}, std {np.sqrt(at_500.variance()):.6f}")
print("scan of the window:        n %d, mean %.6f, std %.6f" % window_state(stream, 500.0))
print("most buckets ever held in memory:", peak)

big_offset = 1e9 + np.random.default_rng(0).normal(size=100_000)       # true variance 1, mean 1e9
wf = Welford()
for v in big_offset:
    wf.update(v)
print(f"variance from running sums of x and x^2: {naive_variance_from_sums(big_offset):.3f}")
print(f"variance from Welford:                   {wf.variance(0):.6f}   (np.var: {np.var(big_offset):.6f})")
```

Expected output:

```text
bucketed Welford at t = 500: n 258, mean 18.679731, std 4.800864
scan of the window:        n 258, mean 18.679731, std 4.800864
most buckets ever held in memory: 13
variance from running sums of x and x^2: 1152.000
variance from Welford:                   1.000257   (np.var: 1.000257)
```

The merged accumulators give the same count, mean and standard deviation as scanning the window, while holding at most 13 buckets (12 in the window, plus the one filling) for 1,214 events. The last two lines are the cautionary tale: with the mean near 10⁹ and the true variance near 1, the running-sums formula returns 1152.000, over a thousand times too large and unrelated to the data. Welford returns 1.000257, equal to NumPy's.

## Use it

```python
import copy
from mlpat_ckpt_extra import bce

# Checkpoints: the PyTorch idiom is a dictionary of state, not a pickled object.
state = {"model": best_net.state_dict(), "epoch": best_epoch}
restored = small_net()
restored.load_state_dict(copy.deepcopy(state["model"]))
print("restored model reproduces the checkpoint's validation loss:", np.isclose(bce(restored, x_oval, y_oval), best_loss, atol=1e-6))

# Windowed statistics: pandas does the same work with a time-based window.
print("pandas time window equals our window state at close time 500:",
      np.allclose(stream.loc[(stream.t > 380) & (stream.t <= 500), "delay"].agg(["count", "mean", "std"]).to_numpy(), window_state(stream, 500.0)))

# Variance: NumPy and the standard library are both stable.
import statistics
print("statistics.pvariance on the offset data:", round(statistics.pvariance(big_offset[:1000].tolist()), 3),
      "| np.var:", round(float(np.var(big_offset[:1000])), 3))
```

Expected output:

```text
restored model reproduces the checkpoint's validation loss: True
pandas time window equals our window state at close time 500: True
statistics.pvariance on the offset data: 0.954 | np.var: 0.954
```

Each library call reproduces ours.

`torch.save` and `torch.load` of such a dictionary are the checkpoints of pattern 12; `scipy.interpolate.RegularGridInterpolator` is the lookup table that Useful Overfitting must beat; `pandas.Series.rolling("2h")` is a time-based window; `scipy.stats.ks_2samp` is the split check (the same test serves drift detection in [14.8](../../14-ml-production/08-monitoring-and-drift/README.md)). Frameworks wrap virtual epochs in a "steps per epoch" setting and a "save every N steps" callback. Feature stores and stream processors (15.10) keep window state for you, with the same contract as the `state` dictionary above.

## Common mistakes

- **Using Useful Overfitting on a function with noise or on a table you could simply store.** The pattern needs a deterministic function and queries from the training set. A 357-number table inside an 8,577-parameter network is a worse lookup table.
- **Trusting a surrogate away from its grid.** Between grid points the error is real; for a chaotic function it is large even on the grid. Test off the grid before shipping.
- **Letting epochs define the run.** A change in data size or batch size then silently changes training length and checkpoint count. Count examples.
- **Fine-tuning from the last checkpoint of an overfit run.** In step 6 it was a worse starting point than a fresh network.
- **Chaining two moduli that share a factor.** The conditions are dependent. Derive one number from the hash and test ranges of it.
- **Using a column of the split key as a feature.** The model can then memorise the entity. `check_split_key` flags it.
- **Adding a new category without a bridge.** A union schema leaves the old category with no serving-time meaning, and the old rows teach the model nothing about the new categories.
- **Computing variance from running sums of squares.** Subtracting two large, nearly equal numbers destroys the answer. Use Welford, or merge Welford accumulators.

## Summary

- Useful Overfitting suits a deterministic simulator queried on or near its training grid. It reached under 0.5% of the range on the grid, but a table that small is better as a lookup, a chaotic map cannot be learned from a coarse grid, and a physics-informed network is right inside its collocation interval and wrong outside.
- Count training in virtual epochs (examples), so that steps and checkpoints depend on the batch size and total, not on the data size. A good earlier checkpoint warm-starts fine-tuning better than an overfit final one, and weight decay narrows the gap between best and final epoch.
- A hash split needs a key with at least 3 × modulus distinct values, which is not a feature, and a label whose distribution matches across splits (KS). Hash whole rows to keep duplicates together. Derive sampling and splitting from *one* modulus.
- Bridged Schema maps an old category to a distribution over the new ones (frequencies from new data), statically or by sampling. It beat new-data-only and the union schema, and the evaluation-set size and the number of old rows are hyperparameters to measure.
- Windowed Inference fits statistics on a schedule, stores them, and scores each event against the latest stored state. Keep per-bucket Welford accumulators and merge them; never subtract running sums of squares.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly Media. Patterns Useful Overfitting, Checkpoints, Repeatable Splitting, Bridged Schema, Windowed Inference.
- Raissi, M., Perdikaris, P., Karniadakis, G. E. (2019). Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686-707. https://doi.org/10.1016/j.jcp.2018.10.045
- Sirignano, J., Spiliopoulos, K. (2018). DGM: a deep learning algorithm for solving partial differential equations. *Journal of Computational Physics*, 375, 1339-1364. https://doi.org/10.1016/j.jcp.2018.08.029
- May, R. M. (1976). Simple mathematical models with very complicated dynamics. *Nature*, 261, 459-467.
- Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., Sutskever, I. (2020). Deep double descent: where bigger models and more data hurt. *ICLR 2020*. https://arxiv.org/abs/1912.02292
- Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419-420.
- Chan, T. F., Golub, G. H., LeVeque, R. J. (1983). Algorithms for computing the sample variance: analysis and recommendations. *The American Statistician*, 37(3), 242-247.
