# 12.23 Model merging

> Track: **Deep** · Time: ~75 min · Prerequisites: [12.13 LoRA and PEFT](../13-lora-and-peft/README.md), [12.9 Mixture of experts](../09-mixture-of-experts/README.md), [12.12 Instruction tuning](../12-instruction-tuning/README.md), [8.2 The multilayer perceptron](../../08-deep-learning-core/02-multilayer-perceptron/README.md)
>
> You will be able to: combine several fine-tuned models into one without training, using weight averaging, task arithmetic, SLERP, TIES and DARE, say why these work only when the models share a starting point, stack layers to make a deeper model, build a mixture of experts from a dense model, and merge LoRA adapters by concatenation.

**Origin.** Averaging the weights of models trained from one pretrained start was shown to improve accuracy without extra inference cost under the name "model soups" ([Wortsman et al. 2022](#references)). Task vectors, the difference between fine-tuned and pretrained weights, and arithmetic on them come from [Ilharco et al. 2023](#references). TIES resolves sign conflicts between task vectors ([Yadav et al. 2023](#references)); DARE shows that most of a fine-tuning delta can be dropped at random ([Yu et al. 2024](#references)). SLERP is the spherical interpolation of [Shoemake 1985](#references), applied to weights by the open-source merging community. Depth up-scaling is the SOLAR recipe ([Kim et al. 2023](#references)), and building a mixture of experts from a dense model is sparse upcycling ([Komatsuzaki et al. 2023](#references)).

## Why this matters

Fine-tuning gives you one model per skill: a coder, a summariser, a model for your support tickets. Serving five of them costs five times the memory, and training one model on all the data at once means re-running a large job every time a skill is added. Merging offers a cheap alternative: combine the weights of the specialists into a single model, in seconds and on a CPU, with no gradient step. It does not always work, and the reasons it sometimes fails teach you what the weights of a network mean.

## Intuition

Treat every model with the same architecture as a point in a very high-dimensional space, one coordinate per parameter. Fine-tuning from a shared pretrained model moves that point a short distance in some direction, and the arrow from the pretrained point to the fine-tuned one is a **task vector**. Three ideas follow.

1. **Models from one start live in one basin.** Two networks trained from different random initialisations learn the same function with different, scrambled units, so the straight line between them passes through bad models. Two fine-tunes of the same pretrained model usually do not: the straight line between them stays in a region of low loss. That is why averaging works for fine-tunes and not for independent models.
2. **Task vectors add.** If one arrow means "learn skill A" and another "learn skill B", their sum approximately means both, and a negative arrow approximately removes a skill.
3. **Arrows interfere.** Most entries of a task vector are small and noisy, and different tasks push the same weight in opposite directions. Methods such as TIES and DARE are ways of throwing away the noise before adding.

| method | what it does | needs | typical use |
| --- | --- | --- | --- |
| weight average (soup) | mean of the weights | same architecture and shared start | several runs of one task |
| task arithmetic | base + sum of scaled task vectors | shared start, a base model | add or remove skills |
| SLERP | interpolate along the arc between two models | two models | blend a pair, keep weight norm |
| TIES, DARE | prune and sign-align vectors, then add | shared start | merge many fine-tunes |
| depth up-scaling | repeat layers of one model | one model, a little training | a bigger model from a smaller one |
| upcycling | copy the dense feed-forward block into experts | one dense model, training | a mixture of experts |
| LoRA concatenation | one adapter whose update is the sum | two adapters | combine adapters |

Our toy is small on purpose. The "pretrained model" is a 64-128-11 network trained to tell odd digits from even ones, so it has useful features but cannot name a digit. Each "skill" is recognising two of the ten digits (task 1 is the digits 0 and 1, task 2 is 2 and 3, and so on), learned by fine-tuning ten one-vs-rest output units, where only the two units of that task receive gradient. Because the model computes all ten outputs, a merged model has to get every digit right with all ten units competing. The code is in [`src/`](src/).

## The idea, precisely

Write θ₀ for the base weights and θᵢ for the weights after fine-tuning on task i, all flattened into vectors. The task vector is τᵢ = θᵢ − θ₀.

**Weight average.** θ = (1/n) Σ θᵢ. When all θᵢ come from the same θ₀, this equals θ₀ + (1/n) Σ τᵢ: an average of task vectors.

**Task arithmetic.** θ = θ₀ + λ Σᵢ τᵢ, where the scale λ is chosen on held-out data. With one vector and λ = −1 you move away from the fine-tuned direction, θ₀ − τ.

**SLERP.** The angle ω between two vectors a and b satisfies cos ω = a·b / (|a||b|). The point a fraction t along the arc is

```text
slerp(t; a, b) = [ sin((1 − t) ω) a + sin(t ω) b ] / sin ω
```

If a and b have the same length, so does every point of the arc, while the straight-line midpoint (a + b)/2 is shorter by the factor cos(ω/2). In a network, SLERP is applied to every parameter tensor separately. When the vectors are nearly parallel, sin ω approaches zero and the formula becomes numerically fragile, so implementations fall back to linear interpolation, which is its limit as ω → 0.

**TIES.** Given task vectors τ₁ … τₙ: (1) *trim* each one to its largest-magnitude entries (for instance the top 20 percent), (2) *elect* for every entry the sign carrying the larger total mass, (3) average, entry by entry, only the surviving values that agree with the elected sign. Entries on which no vector agrees become zero. The point is that plain averaging lets a large positive value and a large negative value cancel, which wastes both.

**DARE.** Drop every entry of a task vector independently with probability p and multiply the survivors by 1/(1 − p). The expected value of each entry is unchanged: (1 − p) · v/(1 − p) = v. It can be applied before any of the merges above.

**Depth up-scaling.** Take a model with n blocks. Make two copies, remove the last m blocks from the first and the first m from the second, and join them: 2(n − m) blocks. The seam is chosen so that neighbouring blocks in the new model look like neighbours in the old one, wherever possible. The new model needs a short period of further training.

**Sparse upcycling.** Replace the feed-forward block of a dense transformer by E copies of itself plus a freshly initialised router that picks the top k of the E experts for every token and mixes them with renormalised gate weights. As all experts are identical at the start, the output equals the dense model's output for any router, so the upcycled model starts exactly where the dense one finished and then learns to specialise. Chapter [12.9](../09-mixture-of-experts/README.md) covers mixtures of experts.

**LoRA concatenation.** A LoRA adapter ([12.13](../13-lora-and-peft/README.md)) adds ΔW = (α/r) B A with B of shape out × r and A of shape r × in. Two adapters of ranks r₁ and r₂ give ΔW₁ + ΔW₂ = [s₁B₁, s₂B₂] · [A₁; A₂] with sᵢ = αᵢ/rᵢ: one adapter of rank r₁ + r₂ whose factors are the concatenated ones. Averaging the factors B and A separately would not give the average of the products.

## Build it

We use the digits data from scikit-learn (1,797 images of 8 by 8 pixels) with a 60/40 train/test split.

### Step 1: a base model and five task vectors

```python
import copy
import sys
import torch
from model_merging import *

sys.path.append("../13-lora-and-peft/src")        # chapter 12.13's tiny GPT, used in step 6
torch.set_num_threads(1)
xtr, xte, ytr, yte = digits_data(0)
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
base = pretrain_base(0)
print(f"base: accuracy on all ten classes {accuracy(base, xte, yte):.3f} (chance is about 0.100)")
fts = [train_units(copy.deepcopy(base), xtr, ytr, cl, steps=120, lr=1e-2, seed=k, hidden_lr_scale=0.1)
       for k, cl in enumerate(TASKS)]
for cl, m in zip(TASKS, fts):
    print(f"finetuned on {cl}: own task {task_accuracy(m, xte, yte, cl):.3f}, all ten classes {accuracy(m, xte, yte):.3f}")
tv = [task_vector(m, base) for m in fts]
print("task vector length", tv[0].numel(), "norms", [round(v.norm().item(), 2) for v in tv])
```

Expected output:

```text
base: accuracy on all ten classes 0.143 (chance is about 0.100)
finetuned on (0, 1): own task 0.917, all ten classes 0.310
finetuned on (2, 3): own task 0.889, all ten classes 0.280
finetuned on (4, 5): own task 0.938, all ten classes 0.330
finetuned on (6, 7): own task 0.944, all ten classes 0.335
finetuned on (8, 9): own task 0.627, all ten classes 0.223
task vector length 9739 norms [5.22, 5.03, 4.87, 5.07, 5.42]
```

The base is nearly at chance on digits. Each fine-tune is good at its own two digits and, because the other eight output units never learned anything, poor on all ten: no single specialist is a classifier for everything. Merging aims to get that ability back without training on all digits. (We slow the first layer to a tenth of the readout's learning rate, so the fine-tunes stay close to the base; a large step away from the base is what makes merging fail.) The fifth task is the weakest, and it will stay the weakest after merging.

### Step 2: why models from one start can be averaged

We train pairs of networks on all ten digits, once from the shared base and once from two independent random initialisations, and measure the loss along the straight line θ(t) = (1 − t) θ_a + t θ_b. The *barrier* is how far the loss on the path rises above the worse endpoint.

```python
allc = tuple(range(10))
members = [train_units(copy.deepcopy(base), xtr, ytr, allc, steps=150, lr=lr, seed=s, hidden_lr_scale=0.5)
           for s, lr in enumerate((3e-3, 5e-3, 8e-3))]
indep = [train_units(make_mlp(11 + s, 128), xtr, ytr, allc, steps=300, lr=3e-3, seed=s) for s in range(2)]
for name, (p, q) in {"same base": (members[0], members[2]), "independent": tuple(indep)}.items():
    path = interpolation_losses(p, q, xte, yte, n=5)
    print(f"{name:12s} loss along the path {[round(v, 3) for v in path]}  barrier {barrier(path):+.3f}")
print("members", [round(accuracy(m, xte, yte), 3) for m in members])
print(f"soup of the three  {accuracy(average(members), xte, yte):.3f}")
print(f"ensemble of three  {ensemble_accuracy(members, xte, yte):.3f}")
```

Expected output:

```text
same base    loss along the path [0.109, 0.088, 0.072, 0.058, 0.048]  barrier +0.000
independent  loss along the path [0.038, 0.079, 0.123, 0.08, 0.038]  barrier +0.085
members [0.918, 0.935, 0.943]
soup of the three  0.936
ensemble of three  0.937
```

From the shared base the loss falls steadily from one end to the other: no barrier. The independent pair has a clear bump in the middle. (Accuracy is more forgiving than loss: in a network this small the independent midpoint kept most of its accuracy in our runs, so look at the loss to see the damage.) The soup, the plain average of three fine-tunes from one base, lands inside the range of its members and next to the *ensemble*, which averages the outputs of three models and therefore costs three forward passes. The soup costs one. In large models soups of fine-tunes often beat their members; here the three members are already close, so expect a tie.

### Step 3: task arithmetic

Add all five task vectors with one scale λ and sweep it, then subtract a single task vector to see whether a skill can be removed.

```python
def per_task(m):
    return [round(task_accuracy(m, xte, yte, cl), 2) for cl in TASKS]

print("lambda  overall  per task")
for lam in (0.1, 0.2, 0.3, 0.5, 1.0):
    m = apply_vectors(base, tv, lam)
    print(f"{lam:5.1f}   {accuracy(m, xte, yte):.3f}   {per_task(m)}")
print(f"ensemble of the five finetunes (five forward passes): {ensemble_accuracy(fts, xte, yte):.3f}")
neg = apply_vectors(base, [tv[0]], -1.0)
print(f"base minus task 1:  task-1 accuracy {task_accuracy(neg, xte, yte, TASKS[0]):.3f}  "
      f"(finetune had {task_accuracy(fts[0], xte, yte, TASKS[0]):.3f}), overall {accuracy(neg, xte, yte):.3f}")
```

Expected output:

```text
lambda  overall  per task
  0.1   0.779   [0.76, 0.94, 0.94, 0.97, 0.27]
  0.2   0.804   [0.8, 0.94, 0.97, 0.99, 0.31]
  0.3   0.814   [0.81, 0.92, 0.97, 0.99, 0.36]
  0.5   0.782   [0.76, 0.89, 0.97, 0.97, 0.32]
  1.0   0.683   [0.53, 0.75, 0.99, 0.93, 0.21]
ensemble of the five finetunes (five forward passes): 0.947
base minus task 1:  task-1 accuracy 0.326  (finetune had 0.917), overall 0.065
```

Adding the five vectors at λ = 0.3 reaches about 0.81 overall, far above any single specialist (0.22 to 0.34) from step 1, with no training on all ten digits. The ensemble of the five specialists is better still, but it runs five models for every input. The λ sweep has an interior optimum: too small and each skill is faint, too large and the vectors overwrite each other (at λ = 1.0, task 1 has dropped to 0.53). The weak fifth task never gets past 0.4.

Negation takes task-1 accuracy from 0.917 down to 0.326, so the skill is largely gone. But overall accuracy falls to 0.065, below the untouched base's 0.143: the base has no trained digit units besides the ones we pushed backwards, so in this toy "base minus τ" is a damaged model, not a surgical removal. Task-vector negation is used on real models to reduce one behaviour, such as toxic output, and is evaluated on whether the other abilities survive; check that, as we just did.

### Step 4: SLERP

```python
p, q = fts[0], fts[1]
lin, sph = average([p, q]), slerp_models(0.5, p, q)
print(f"parameter norm: ends {flat(p).norm():.2f} and {flat(q).norm():.2f}, linear midpoint {flat(lin).norm():.2f}, slerp midpoint {flat(sph).norm():.2f}")
print("first-layer weight norm:", [round(m[0].weight.norm().item(), 3) for m in (p, q, lin, sph)])
for name, m in (("linear", lin), ("slerp", sph)):
    print(f"{name:7s} accuracy on tasks 1 and 2: {per_task(m)[:2]}")
a, b = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 3.0])
print("two perpendicular vectors of length 3: linear midpoint length", round(((a + b) / 2).norm().item(), 3), "slerp midpoint length", round(slerp(0.5, a, b).norm().item(), 3))
```

Expected output:

```text
parameter norm: ends 10.24 and 10.11, linear midpoint 9.51, slerp midpoint 10.18
first-layer weight norm: [9.13, 9.029, 8.861, 9.079]
linear  accuracy on tasks 1 and 2: [0.5, 0.74]
slerp   accuracy on tasks 1 and 2: [0.5, 0.74]
two perpendicular vectors of length 3: linear midpoint length 2.121 slerp midpoint length 3.0
```

For two vectors of the same length at right angles the linear midpoint is shorter by the factor cos 45° = 0.707 (2.121 against 3), and SLERP keeps the length at 3. The effect on two real fine-tunes is much smaller because their weights are nearly parallel (they share the base), and the accuracy of the two merges is identical here. SLERP matters when the two models are far apart, since the shrunken weights of a linear midpoint have smaller activations. Its use is also limited to two models at a time.

### Step 5: TIES and DARE

Task vectors disagree about the sign of the same weight. We measure it, and then try the repairs. To keep the experiment honest about what TIES is for, we apply it to the first layer's weights, where the tasks share parameters, and add the output-layer deltas as they are (each task trained a different output unit, so there is no conflict there).

```python
H = sum(p.numel() for p in base[0].parameters())          # number of first-layer parameters
hv = [v[:H] for v in tv]
print(f"entries with a sign conflict, first layer: raw {interference(hv):.3f}, after keeping the top 20%: {interference([trim(v, 0.2) for v in hv]):.3f}")

def merge_first_layer(delta, lam):
    out = flat(base).clone()
    out[:H] += lam * delta
    out[H:] += lam * sum(v[H:] for v in tv)
    return with_flat(base, out)

def report(name, m):
    print(f"{name:34s} overall {accuracy(m, xte, yte):.3f}  {per_task(m)}")

report("task arithmetic, lambda 0.3", apply_vectors(base, tv, 0.3))
for lam in (0.3, 0.5, 1.0):
    report(f"TIES (top 20%), lambda {lam}", merge_first_layer(ties_merge(hv, 0.2), lam))
g = torch.Generator().manual_seed(0)
for pdrop in (0.5, 0.9):
    report(f"DARE p={pdrop} then add, lambda 0.3", merge_first_layer(sum(dare(v, pdrop, g) for v in hv), 0.3))
```

Expected output:

```text
entries with a sign conflict, first layer: raw 0.939, after keeping the top 20%: 0.295
task arithmetic, lambda 0.3        overall 0.814  [0.81, 0.92, 0.97, 0.99, 0.36]
TIES (top 20%), lambda 0.3         overall 0.800  [0.74, 0.92, 0.97, 0.97, 0.39]
TIES (top 20%), lambda 0.5         overall 0.803  [0.78, 0.9, 0.97, 0.97, 0.39]
TIES (top 20%), lambda 1.0         overall 0.758  [0.66, 0.85, 0.97, 0.95, 0.35]
DARE p=0.5 then add, lambda 0.3    overall 0.793  [0.78, 0.92, 0.97, 0.98, 0.3]
DARE p=0.9 then add, lambda 0.3    overall 0.807  [0.86, 0.94, 0.94, 0.87, 0.42]
```

The sign-conflict rate of the first layer is very high before trimming (94 percent of the entries that any task moves are pushed up by at least one task and down by another), and falls to about 0.30 after keeping only the largest 20 percent of each vector. That much is as the method claims. The accuracy gain over plain task arithmetic, however, does not show up here: TIES lands at best within 0.02 of the plain sum, and DARE's result depends on the random draw. With five small tasks on a 64-input network there is little redundancy to remove and few conflicts that matter; these methods earn their keep when merging many large fine-tunes. Check the claim instead of assuming it, which is the real lesson.

DARE's premise is that most of a fine-tuning delta is redundant. We can test that directly on one task vector by dropping entries and rescaling.

```python
g = torch.Generator().manual_seed(0)
for pdrop in (0.0, 0.5, 0.9, 0.99):
    v = dare(tv[0], pdrop, g) if pdrop > 0 else tv[0]
    m = apply_vectors(base, [v], 1.0)
    print(f"drop probability {pdrop:4.2f}: task-1 accuracy {task_accuracy(m, xte, yte, TASKS[0]):.3f}, nonzero entries {(v != 0).float().mean():.1%}")
mask = torch.rand(tv[0].shape, generator=g) >= 0.9
print(f"drop 0.90 without the 1/(1-p) rescale: {task_accuracy(apply_vectors(base, [tv[0] * mask], 1.0), xte, yte, TASKS[0]):.3f}")
```

Expected output:

```text
drop probability 0.00: task-1 accuracy 0.917, nonzero entries 68.0%
drop probability 0.50: task-1 accuracy 0.903, nonzero entries 34.7%
drop probability 0.90: task-1 accuracy 0.528, nonzero entries 7.0%
drop probability 0.99: task-1 accuracy 0.000, nonzero entries 0.6%
drop 0.90 without the 1/(1-p) rescale: 0.472
```

Half of the delta can be discarded with almost no loss (0.917 down to about 0.90). At 90 percent the accuracy halves, and at 99 percent it is gone. The published finding is that large language models tolerate drop rates of 90 percent or more because their deltas are tiny and highly redundant; our network, with about 10,000 parameters, has no such slack. The rescale matters: without the 1/(1 − p) factor, the same dropped vector does worse. Whether a model tolerates the drop is a property of the model, which is why you test it.

### Step 6: stacking layers, and a mixture of experts from a dense model

Depth up-scaling takes the tiny GPT of chapter 12.13, trains it, builds a six-block model from its four blocks, and trains both for the same extra number of steps. The training takes about half a minute.

```python
from lora_gpt import CharTokenizer, GPTConfig, TinyGPT, eval_loss, train_lm

text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text))
cut = int(0.9 * len(data))
tr, va = data[:cut], data[cut:]
torch.manual_seed(0)
g4 = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=4, n_head=4, d_model=64))
train_lm(g4, tr, steps=300, lr=3e-3)
st = stack_gpt(g4, 1)                       # blocks 0-2 then blocks 1-3: six blocks
ctl = copy.deepcopy(g4)
print(f"4 blocks, {sum(p.numel() for p in g4.parameters()):,} parameters: validation loss {eval_loss(g4, va):.3f}")
print(f"6 blocks, {sum(p.numel() for p in st.parameters()):,} parameters, no more training: {eval_loss(st, va):.3f}")
train_lm(ctl, tr, steps=100, lr=1e-3)
train_lm(st, tr, steps=100, lr=1e-3)
print(f"after 100 more steps:  4 blocks {eval_loss(ctl, va):.3f}   6 blocks {eval_loss(st, va):.3f}")
```

Expected output:

```text
4 blocks, 212,158 parameters: validation loss 2.120
6 blocks, 312,126 parameters, no more training: 2.168
after 100 more steps:  4 blocks 1.999   6 blocks 1.991
```

The stacked model is deeper and has 47 percent more parameters, and it starts only slightly worse than the model it came from (the seam damages it a little). After the same 100 steps it is level with the control that kept four blocks. At this scale the extra depth buys nothing yet; the SOLAR result is for a much larger model trained for much longer, where the stack gives a better starting point than random initialisation.

Upcycling is the same idea applied to width. We copy a dense feed-forward block into four experts and check that the output is unchanged.

```python
torch.manual_seed(0)
dense = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 16))
moe = UpcycledFFN(dense, d_model=16, n_experts=4, top_k=2)
x = torch.randn(3, 5, 16)
print("largest difference between the MoE and the dense block:", f"{(moe(x) - dense(x)).abs().max().item():.2e}")
n_dense = sum(p.numel() for p in dense.parameters())
n_moe = sum(p.numel() for p in moe.parameters())
print(f"parameters: dense {n_dense}, upcycled {n_moe} (experts {4 * n_dense} + router {n_moe - 4 * n_dense}); active per token: {2 * n_dense} of them")
```

Expected output:

```text
largest difference between the MoE and the dense block: 8.94e-08
parameters: dense 2128, upcycled 8576 (experts 8512 + router 64); active per token: 4256 of them
```

The mixture starts as an exact copy of the dense model, so it begins training at the dense model's loss rather than from scratch, with four times the feed-forward parameters and only twice the compute per token (two of four experts). Training then makes the experts differ.

### Step 7: merging LoRA adapters by concatenation

```python
g = torch.Generator().manual_seed(0)
B1, A1 = torch.randn(32, 4, generator=g), torch.randn(4, 24, generator=g)
B2, A2 = torch.randn(32, 8, generator=g), torch.randn(8, 24, generator=g)
B, A = concat_lora(B1, A1, 8.0, B2, A2, 16.0)
want = lora_delta(B1, A1, 8.0) + lora_delta(B2, A2, 16.0)
print("concatenated adapter shapes:", tuple(B.shape), tuple(A.shape))
print("matches the sum of both updates:", torch.allclose(B @ A, want, atol=1e-4))
naive = lora_delta((B1 + B2[:, :4]) / 2, (A1 + A2[:4]) / 2, 8.0)
print(f"relative error of averaging the factors instead: {((naive - want / 2).norm() / (want / 2).norm()).item():.2f}")
```

Expected output:

```text
concatenated adapter shapes: (32, 12) (12, 24)
matches the sum of both updates: True
relative error of averaging the factors instead: 0.84
```

The concatenated adapter reproduces the sum of the two updates exactly, at the price of a rank equal to the sum of the ranks (12 here). The naive route of averaging B's and A's separately is badly wrong, because the product of averages is not the average of the products. After merging, the update can be added into the base weights, so serving has no extra latency ([12.13](../13-lora-and-peft/README.md)).

## Use it

PyTorch has a weight averager for the same operation as our `average`: `torch.optim.swa_utils.AveragedModel` keeps a running mean of the parameters of the models fed to it. `torch.lerp` is the standard linear interpolation.

```python
from torch.optim.swa_utils import AveragedModel

ours = average(members)
swa = AveragedModel(copy.deepcopy(members[0]))
for m in members:
    swa.update_parameters(m)
print("max difference to torch's AveragedModel:", f"{(flat(ours) - flat(swa.module)).abs().max().item():.2e}")
mid = torch.lerp(flat(members[0]), flat(members[2]), 0.5)
print("max difference to torch.lerp:", f"{(mid - flat(average([members[0], members[2]]))).abs().max().item():.2e}")
```

Expected output:

```text
max difference to torch's AveragedModel: 2.98e-08
max difference to torch.lerp: 1.49e-08
```

For language models you rarely write merging code yourself: the open-source `mergekit` tool reads a YAML description of the recipe (method, models, weights per model, density for TIES and DARE) and writes a new checkpoint. A sketch, not run because it needs model downloads and the options change between versions:

```yaml
# no-run
merge_method: ties
base_model: your-org/base-7b
models:
  - model: your-org/coder-7b
    parameters: {density: 0.5, weight: 0.5}
  - model: your-org/math-7b
    parameters: {density: 0.5, weight: 0.5}
parameters: {normalize: true}
dtype: bfloat16
```

## Common mistakes

- **Merging models with different starting points.** Independent networks have scrambled units and a loss barrier between them. Merge fine-tunes of the same base only.
- **Using a fixed λ without checking.** The best scale depends on the number of models and the tasks. Sweep it on held-out data and expect a peak, not a plateau.
- **Merging into a mixture without remembering what was lost.** A merged model is rarely as good on any one task as its specialist. If one skill matters more, give its vector a larger weight, or serve the specialist.
- **Assuming TIES and DARE always help.** On small or well-separated tasks they match plain arithmetic. Measure the sign conflict and the effect of dropping before adding complexity.
- **Averaging LoRA factors.** The product of two averaged factors is not the average of the two products. Concatenate, or merge each adapter into the weights first.
- **Believing a merge is a free lunch.** A merge costs no training but needs evaluation: every candidate recipe has to be scored on every task it should keep.

## Summary

- A task vector is the fine-tuned weights minus the base weights; weight averaging, task arithmetic, SLERP, TIES and DARE are all operations on them.
- Merging works from a shared pretrained start: the loss along the line between two such fine-tunes is flat, while independent networks have a barrier.
- Task arithmetic reached 0.81 overall on ten digits from five specialists that scored 0.22 to 0.34 alone, and the scale λ has an interior optimum; negation damaged the model more than it removed one skill.
- TIES cut sign conflicts from about 0.94 to 0.30 but did not beat plain arithmetic in the toy; DARE tolerates dropping half the delta and breaks at 90 percent.
- SLERP keeps the weight norm that a linear midpoint shrinks; depth up-scaling and sparse upcycling reuse a trained model as the start of a larger one; concatenating LoRA factors adds adapters exactly.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Wortsman, M., Ilharco, G., Gadre, S. Y., et al. (2022). Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. *ICML 2022*. https://arxiv.org/abs/2203.05482
- Ilharco, G., Ribeiro, M. T., Wortsman, M., et al. (2023). Editing models with task arithmetic. *ICLR 2023*. https://arxiv.org/abs/2212.04089
- Yadav, P., Tam, D., Choshen, L., Raffel, C., Bansal, M. (2023). TIES-Merging: resolving interference when merging models. *NeurIPS 2023*. https://arxiv.org/abs/2306.01708
- Yu, L., Yu, B., Yu, H., Huang, F., Li, Y. (2024). Language models are Super Mario: absorbing abilities from homologous models as a free lunch. *ICML 2024*. https://arxiv.org/abs/2311.03099
- Kim, D., Park, C., Kim, S., et al. (2023). SOLAR 10.7B: scaling large language models with simple yet effective depth up-scaling. https://arxiv.org/abs/2312.15166
- Komatsuzaki, A., Puigcerver, J., Lee-Thorp, J., et al. (2023). Sparse upcycling: training mixture-of-experts from dense checkpoints. *ICLR 2023*. https://arxiv.org/abs/2212.05055
- Shoemake, K. (1985). Animating rotation with quaternion curves. *SIGGRAPH 1985*.
- Frankle, J., Dziugaite, G. K., Roy, D., Carbin, M. (2020). Linear mode connectivity and the lottery ticket hypothesis. *ICML 2020*. https://arxiv.org/abs/1912.05671
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 7 (model merging, upcycling, depth up-scaling and concatenation).
