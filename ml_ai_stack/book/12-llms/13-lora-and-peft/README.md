# 12.13 LoRA and parameter-efficient fine-tuning

> Track: **Core** · Time: ~60 min · Prerequisites: [12.12 Instruction tuning (SFT)](../12-instruction-tuning/README.md), [2.8 Singular value decomposition](../../02-math-foundations/08-singular-value-decomposition/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: implement a LoRA layer from scratch, prove it starts as the original layer and merges back into one weight matrix, count its parameters, and fine-tune a small GPT with a few percent of its weights trainable.

**Origin.** Low-Rank Adaptation (LoRA) was introduced by Hu et al. (2022, ICLR; arXiv 2021), building on the observation of Aghajanyan et al. (2021) that fine-tuning has a low "intrinsic dimension". QLoRA (Dettmers et al. 2023) combined it with a 4-bit quantised base model so that a 65B model could be fine-tuned on a single 48 GB GPU ([references](#references)).

## Why this matters

Fully fine-tuning a 7-billion-parameter model with Adam in mixed precision needs about 16 bytes per parameter for weights, gradients and optimizer state (Rajbhandari et al. 2020): roughly 112 GB, more than any single consumer GPU. And every fine-tuned variant is another full copy of the model to store and serve. LoRA freezes the pretrained weights and learns a small low-rank correction instead. Trainable parameters drop by orders of magnitude, optimizer state shrinks with them, one base model can serve many adapters, and after merging there is no extra inference cost. It is the default way to fine-tune open-weight LLMs.

## Intuition

A linear layer computes y = W x with W of shape d_out × d_in. Fine-tuning changes W to W + ΔW. Full fine-tuning learns every entry of ΔW: for a 4096 × 4096 attention matrix that is 16.8 million numbers.

LoRA bets that the useful ΔW is close to **low rank**: it can be written as a product B A of a tall thin matrix B (4096 × r) and a short wide matrix A (r × 4096), with r small such as 8. Then ΔW costs r × (4096 + 4096) = 65,536 numbers, 0.39% of the full matrix.

```mermaid
flowchart LR
    x[x, d_in] --> W["W (frozen)<br/>d_out x d_in"] --> plus((+)) --> y[y, d_out]
    x --> A["A (trainable)<br/>r x d_in"] --> B["B (trainable)<br/>d_out x r, starts at 0"] --> s["x alpha/r"] --> plus
```

Two details make it work in practice:

- **B starts at zero**, so B A = 0 and the adapted model is exactly the pretrained model at step 0. Training starts from what the model already knows instead of from a random perturbation.
- **Merging.** After training, W' = W + (α/r) B A is just another d_out × d_in matrix. Replace W by W' and inference is as fast as the original. Keep A and B separate instead, and you can swap adapters per request on one shared base.

## The idea, precisely

For a frozen weight W₀ ∈ ℝ^(d_out × d_in), LoRA with rank r and scale α computes

```text
h = W₀ x + (α / r) · B A x,    A ∈ ℝ^(r × d_in),  B ∈ ℝ^(d_out × r)
```

Only A and B are trained. Hu et al. initialise A randomly and B = 0. (Implementations differ in the random distribution: the paper uses a Gaussian; Raschka's book and the `peft` library use the same Kaiming-uniform init as `nn.Linear`, which we follow.)

**Parameter count.** Full: d_out · d_in. LoRA: r (d_in + d_out). Ratio r (d_in + d_out) / (d_in d_out), which for a square d × d matrix is 2r/d.

**Rank.** rank(B A) ≤ r, because every column of B A is a combination of the r columns of B. By the Eckart–Young theorem ([2.8](../../02-math-foundations/08-singular-value-decomposition/README.md)), LoRA can represent exactly the updates of rank at most r. For any other update ΔW, Eckart–Young says the closest rank-r matrix (in Frobenius norm) is the truncated SVD, with squared error equal to the sum of the dropped squared singular values (exercise 3). Hu et al. found ranks as small as 1 to 8 enough for GPT-3 on their benchmarks, and Aghajanyan et al. measured low intrinsic dimension for fine-tuning in general, which is why the bet pays off.

**Why scale by α/r.** If you change r, the scale keeps the initial magnitude of the update roughly comparable, so you need to re-tune the learning rate less. A common choice is α = 2r or α fixed at 16. rsLoRA (Kalajdzievski 2023) argues for α/√r instead so that large ranks still learn.

**Gradients at step 0.** With B = 0, the gradient with respect to A is zero (it is (α/r) Bᵀ (∂L/∂h) xᵀ), and the gradient with respect to B is not. So the first step moves only B; from then on both move. A test checks this.

**Merging is exact.** For any input, W₀ x + (α/r) B A x = (W₀ + (α/r) B A) x by distributivity of matrix multiplication. The merged layer reproduces the adapted layer up to floating-point rounding.

**Where to put adapters.** Hu et al. adapted only the attention query and value projections of GPT-3. Later practice, including QLoRA, applies LoRA to every linear layer (attention and MLP), which Dettmers et al. found necessary to match full fine-tuning.

**Memory.** LoRA saves memory on gradients and optimizer state for the frozen weights, not on the weights themselves or on activations. QLoRA adds the other half: store the frozen W₀ in a 4-bit format (NormalFloat4), dequantise on the fly, and train A and B in 16-bit. Hu et al. report that for GPT-3 175B, LoRA cut trainable parameters by 10,000× and GPU memory during training by 3×.

**Optimizer memory, and two more tricks.** Adam keeps two float32 numbers per trainable parameter (a running mean and a running mean of squares): 8 bytes per parameter on top of the weight and its gradient. LoRA shrinks this by training few parameters, but full fine-tuning of a 7-billion-parameter model needs 7 × 10⁹ × 8 B = 56 GB for optimizer state alone. An *8-bit optimizer* (Dettmers et al. 2022) stores the two states in 8 bits with block-wise quantization, about a quarter of that, 14 GB for the same model. A *paged optimizer*, used in QLoRA, keeps the optimizer state in memory that the GPU driver can move to CPU memory when the GPU runs out during a spike (a long batch, say) and bring back afterwards, trading some speed for not crashing. Neither changes what is learned, only where the bytes live.

**Bottleneck adapters.** The oldest method in the table is Houlsby et al.'s *adapter*: after the attention sublayer and after the MLP sublayer of every block, insert a small network that projects the d-dimensional output down to r dimensions, applies a nonlinearity, projects back up to d, and adds the result to its own input. Initialise the up-projection at zero and the adapter is the identity, so the model starts as the pretrained model (LoRA's zero B has the same job; LLaMA-Adapter's zero-initialised gate on its prefix tokens uses the same trick). An adapter has d·r + r weights going down and r·d + d going up, 2dr + d + r in all. Unlike LoRA it cannot be merged into the weights, because of the nonlinearity between the two projections, so it adds computation at inference time. Its advantage is modularity: one frozen base with a small adapter set per task, swapped in as needed, as AdapterHub (Pfeiffer et al. 2020) packages.

### Other parameter-efficient methods

| Method | What is trained | Inference cost |
| --- | --- | --- |
| Adapters (Houlsby et al. 2019) | small bottleneck MLPs inserted after sublayers | extra layers at every step |
| Prefix tuning (Li and Liang 2021) | learned key/value vectors prepended at every layer | longer effective context |
| Prompt tuning (Lester et al. 2021) | learned embeddings prepended to the input | longer input |
| IA3 (Liu et al. 2022) | learned scale vectors on keys, values and the MLP hidden activation | element-wise multiplies; can be folded into the weights |
| BitFit (Ben Zaken et al. 2022) | only the existing bias terms | none: same architecture |
| LoRA (Hu et al. 2022) | low-rank B A added to chosen weight matrices | zero after merging |
| QLoRA (Dettmers et al. 2023) | LoRA on a 4-bit quantised frozen base | zero extra after merging (into a 16-bit copy) |

## Build it

The code is in [`src/lora.py`](src/lora.py) and the model in [`src/lora_gpt.py`](src/lora_gpt.py).

### Step 1: a LoRA layer starts as the original layer

```python
import copy
import torch
from lora import LoRALinear, apply_lora, count_parameters, make_fable_corpus, merge_lora

torch.manual_seed(0)
base = torch.nn.Linear(64, 64)
lora = LoRALinear(copy.deepcopy(base), r=4, alpha=8)
x = torch.randn(10, 64)

print("same output at init:", torch.equal(lora(x), base(x)))
print("trainable:", count_parameters(lora, trainable_only=True), "of", count_parameters(lora))
print("formula r*(d_in+d_out):", 4 * (64 + 64), " full layer:", 64 * 64 + 64)
```

Expected output:

```text
same output at init: True
trainable: 512 of 4672
formula r*(d_in+d_out): 512  full layer: 4160
```

The outputs are bit-for-bit equal because B is exactly zero. The total 4,672 is the frozen 4,160 plus the 512 LoRA numbers.

### Step 2: the first gradient moves only B

```python
loss = lora(x).pow(2).mean()
loss.backward()
print("grad A is zero:", torch.count_nonzero(lora.A.grad).item() == 0)
print("grad B is zero:", torch.count_nonzero(lora.B.grad).item() == 0)
print("frozen W has grad:", lora.base.weight.grad is not None)
```

Expected output:

```text
grad A is zero: True
grad B is zero: False
frozen W has grad: False
```

### Step 3: merging is exact

Give B some values, as training would, then merge.

```python
with torch.no_grad():
    lora.B.normal_()
merged = lora.merged()
expected_W = base.weight + (lora.alpha / lora.r) * lora.B @ lora.A
print("merged W equals W + (alpha/r) B A:", torch.allclose(merged.weight, expected_W))
print("max output difference:", f"{(merged(x) - lora(x)).abs().max().item():.1e}")
print("rank of the update:", torch.linalg.matrix_rank(lora.delta_weight()).item())
```

Expected output (the difference is floating-point rounding and can vary in the last digit):

```text
merged W equals W + (alpha/r) B A: True
max output difference: 3.8e-06
rank of the update: 4
```

### Step 4: adapt a pretrained GPT to a new domain

Pretrain a 2-layer character GPT on Shakespeare (400 steps), then adapt it to a new domain, simple fable sentences such as "the shy owl helps the old cat by the river.", in four ways: full fine-tuning, and LoRA with r = 1, 4 and 16 on every linear layer inside the Transformer blocks (attention `qkv` and `proj`, MLP `fc1` and `fc2`). Each fine-tune runs 150 steps. LoRA uses a 10× larger learning rate than full fine-tuning, a common practice because its updates start from zero and are scaled down. The whole cell takes about 30 to 60 seconds.

```python
from lora_gpt import CharTokenizer, GPTConfig, TinyGPT, eval_loss, train_lm

text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
shakes = torch.tensor(tok.encode(text))
split = int(0.9 * len(shakes))
fables = torch.tensor(tok.encode(make_fable_corpus(3000, seed=0)))
fables_val = torch.tensor(tok.encode(make_fable_corpus(300, seed=1)))

torch.manual_seed(0)
pretrained = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=2, n_head=4, d_model=64))
train_lm(pretrained, shakes[:split], steps=400, lr=3e-3)

def report(name, model):
    n_train = count_parameters(model, trainable_only=True)
    print(f"{name:9} trainable {n_train:6d} ({100 * n_train / count_parameters(pretrained):5.1f}%)  "
          f"fable loss {eval_loss(model, fables_val):.2f}  Shakespeare loss {eval_loss(model, shakes[split:]):.2f}")

report("pretrained", pretrained)
full = copy.deepcopy(pretrained)
train_lm(full, fables, steps=150, lr=1e-3)
report("full FT", full)
adapted = {}
for r in (1, 4, 16):
    m = apply_lora(copy.deepcopy(pretrained), r=r, alpha=2 * r, targets=("qkv", "proj", "fc1", "fc2"))
    train_lm(m, fables, steps=150, lr=1e-2)
    adapted[r] = m
    report(f"LoRA r={r}", m)
```

Output on our machine (losses can move by a few hundredths with your PyTorch build):

```text
pretrained trainable 112190 (100.0%)  fable loss 2.23  Shakespeare loss 2.04
full FT   trainable 112190 (100.0%)  fable loss 0.41  Shakespeare loss 4.32
LoRA r=1  trainable   2048 (  1.8%)  fable loss 1.01  Shakespeare loss 3.33
LoRA r=4  trainable   8192 (  7.3%)  fable loss 0.57  Shakespeare loss 3.98
LoRA r=16 trainable  32768 ( 29.2%)  fable loss 0.38  Shakespeare loss 4.55
```

How to read it:

- The pretrained model is mediocre on fables (2.23). Every fine-tune improves it a lot.
- With 1.8% of the parameters trainable, rank 1 already removes most of the gap; rank 4 and 16 approach and match full fine-tuning on the new domain.
- Every method forgets Shakespeare, and the runs that fit the new domain best forget most. LoRA does not prevent forgetting. Here r = 16 at learning rate 1e-2 even forgets more than full fine-tuning at 1e-3 (4.55 against 4.32) at a similar fable loss (0.38 against 0.41): forgetting tracks how far training moves the model, and the learning rate matters as much as the rank, so this comparison is confounded by the 10 times larger LoRA rate. Biderman et al. (2024) compared the methods at scale and found that LoRA learns less and forgets less than full fine-tuning at matched settings, a better trade-off than we can show with one run per setting.
- The percentages are high only because this model is tiny (d = 64, so 2r/d is large). At d = 4096 the same ranks are well under 1%.

### Step 5: merge the adapter and get the same model back

```python
m4 = adapted[4]
before = eval_loss(m4, fables_val)
merge_lora(m4)
print(f"after merge: {count_parameters(m4)} parameters, loss changed by {abs(eval_loss(m4, fables_val) - before):.1e}")
```

Expected output (the last number is rounding noise and varies):

```text
after merge: 112190 parameters, loss changed by 8.9e-09
```

The merged model has exactly the original 112,190 parameters, and its loss differs from the adapter version only by floating-point rounding (around 10⁻⁸ on our machine).

### Step 6: bottleneck adapters, and swapping them

[`src/bottleneck_adapter.py`](src/bottleneck_adapter.py) adds two adapters to every block of the GPT of Step 4 (after attention and after the MLP) with bottleneck r = 15, chosen so that the parameter count (7,996) matches LoRA r = 4 (8,192). We check that a fresh adapter changes nothing, train it on the fable domain of Step 4 with the same learning rate, then add a second adapter set for a second task (the same fables in Title Case) on the same frozen base and swap the two.

```python
from bottleneck_adapter import (adapter_parameter_count, adapter_state, add_adapters, extra_multiply_adds_per_token,
                                set_adapter)

titled = torch.tensor(tok.encode(make_fable_corpus(3000, seed=0).title()))
titled_val = torch.tensor(tok.encode(make_fable_corpus(300, seed=1).title()))

ad = add_adapters(copy.deepcopy(pretrained), "fable", r=15)
print("fresh adapter changes the loss by", abs(eval_loss(ad, fables_val) - eval_loss(pretrained, fables_val)))
d, r = 64, 15
n_ad = count_parameters(ad, trainable_only=True)
lora4 = apply_lora(copy.deepcopy(pretrained), r=4, alpha=8, targets=("qkv", "proj", "fc1", "fc2"))
print(f"trainable {n_ad}: formula 4 adapters x (2dr + d + r) = {4 * adapter_parameter_count(d, r)};  LoRA r=4 has {count_parameters(lora4, trainable_only=True)}")
train_lm(ad, fables, steps=150, lr=1e-2)
print(f"fable loss: adapter {eval_loss(ad, fables_val):.2f}   LoRA r=4 {eval_loss(adapted[4], fables_val):.2f}   (pretrained {eval_loss(pretrained, fables_val):.2f})")

add_adapters(ad, "title", r=15)                  # a second adapter set on the same frozen base
train_lm(ad, titled, steps=150, lr=1e-2)
print(f"{'active adapter':16}{'lower-case fables':>20}{'Title Case fables':>20}")
for name in ["fable", "title", None]:
    set_adapter(ad, name)
    print(f"{str(name):16}{eval_loss(ad, fables_val):20.2f}{eval_loss(ad, titled_val):20.2f}")
print("size of one adapter set:", sum(v.numel() for v in adapter_state(ad, "fable").values()), "numbers, against", count_parameters(pretrained), "in the base")
print("extra multiply-adds per token while an adapter set is active:", extra_multiply_adds_per_token(64, 15, 2), "(0 for a merged LoRA)")
```

```text
fresh adapter changes the loss by 0.0
trainable 7996: formula 4 adapters x (2dr + d + r) = 7996;  LoRA r=4 has 8192
fable loss: adapter 0.63   LoRA r=4 0.57   (pretrained 2.23)
active adapter     lower-case fables   Title Case fables
fable                           0.63                2.70
title                           2.62                0.67
None                            2.23                3.14
size of one adapter set: 7996 numbers, against 112190 in the base
extra multiply-adds per token while an adapter set is active: 7680 (0 for a merged LoRA)
```

A fresh adapter changes nothing (the loss difference is exactly 0.0), because its up-projection starts at zero. With the same number of trainable parameters (7,996 against 8,192) the adapter reaches 0.63 on fables against 0.57 for LoRA, and both are far below the pretrained 2.23: at this size the two methods do about the same, and a single run of each cannot separate them. The swap table shows the practical appeal. One frozen base carries two task adapters of 7,996 numbers each, about 7 percent of the base; with `fable` active the model is good at lower-case fables (0.63) and poor at Title Case (2.70), with `title` active the reverse holds (2.62 against 0.67), and with no adapter the base is poor at both (2.23 and 3.14). The cost is at inference: the adapter set adds 7,680 multiply-adds per token on top of the roughly 98,000 that the frozen linear layers in the two blocks need, about 8 percent more, and because the GELU between its two projections makes it nonlinear it cannot be folded into the weights. A merged LoRA adds nothing, but then it is a different model from the base and you cannot switch it off without keeping both weight sets.

### Step 7: soft prompts, IA3 and BitFit, and which matrices get LoRA

The table in "Other parameter-efficient methods" names five more methods. Three of them are short enough to build next to LoRA on the same model and task as Step 4; [`src/peft_methods.py`](src/peft_methods.py) holds the code.

- **Prompt tuning.** Add k new embedding vectors in front of the input and train only those; the GPT is frozen. We start them from the embeddings of k random characters. The prompt occupies k of the 64 positions, so each training window is 64 − k characters long.
- **IA3.** Multiply the keys, the values and the MLP's hidden activation by learned vectors that start at 1. For d = 64 and two layers that is 2 × (64 + 64 + 256) = 768 numbers. A fresh IA3 model is exactly the original.
- **BitFit.** Train only the parameters that are already biases (including the LayerNorm shifts) and freeze every weight matrix.

All three get 150 steps on the fable domain. Their learning rate is 0.1, ten times LoRA's, because they change a few numbers that have to do all the work. One run of each, one learning rate: treat the ranking as indicative.

```python
from peft_methods import SoftPromptGPT, add_ia3, apply_bitfit, apply_matrix_lora, matrix_lora_parameter_count

def peft_row(name, model, lr):
    train_lm(model, fables, steps=150, lr=lr)
    n = count_parameters(model, trainable_only=True)
    print(f"{name:<26}{n:>8,}{100 * n / count_parameters(pretrained):>7.2f}%   fable loss {eval_loss(model, fables_val):.2f}")

print(f"{'method':<26}{'trainable':>8}{'share':>8}")
peft_row("prompt tuning, k = 8", SoftPromptGPT(copy.deepcopy(pretrained), 8), 0.1)
peft_row("IA3", add_ia3(copy.deepcopy(pretrained)), 0.1)
peft_row("BitFit", apply_bitfit(copy.deepcopy(pretrained)), 0.1)
print("pretrained, untouched:", f"{eval_loss(pretrained, fables_val):.2f}")
```

```text
method                    trainable   share
prompt tuning, k = 8           512   0.46%   fable loss 1.90
IA3                            768   0.68%   fable loss 1.24
BitFit                       1,534   1.37%   fable loss 1.46
pretrained, untouched: 2.23
```

Each improves on the pretrained 2.23. A plausible reading of the order is how much of the network a method can touch: eight prompt vectors only steer what the attention reads, while IA3 rescales paths inside every layer and does better than BitFit with half as many numbers (the toy does not test that explanation). LoRA at rank 4 (8,192 numbers, Step 4) goes further, so for a domain shift this large the extra capacity pays. Compare against the formulas: `ia3_parameter_count(64, 2)` gives 768 and the prompt has 8 × 64 = 512 numbers.

LoRA itself has a design choice that Step 4 hid: which matrices to adapt. With the budget fixed near 8,192 numbers, rank trades against coverage. The fused `qkv` layer is split so that LoRA can be placed on the query and value thirds only (the choice in the original paper), on all attention matrices, on the MLP only, or on everything.

```python
budget_rows = [("q and v only", "qv", 16), ("all attention", "attention", 10), ("MLP only", "ffn", 6), ("attention + MLP", "all", 4)]
print(f"{'LoRA on':<18}{'rank':>5}{'trainable':>11}   fable loss")
for name, mats, r in budget_rows:
    m = apply_matrix_lora(copy.deepcopy(pretrained), r, 2 * r, mats)
    train_lm(m, fables, steps=150, lr=1e-2)
    assert count_parameters(m, trainable_only=True) == matrix_lora_parameter_count(64, 2, r, mats)
    print(f"{name:<18}{r:>5}{count_parameters(m, trainable_only=True):>11,}   {eval_loss(m, fables_val):.2f}")
```

```text
LoRA on            rank  trainable   fable loss
q and v only         16      8,192   0.78
all attention        10      7,680   0.68
MLP only              6      7,680   0.62
attention + MLP       4      8,192   0.54
```

At a similar budget, spreading a low rank across every matrix beats a high rank on two matrices, here by a clear margin, and the MLP (which holds two thirds of each block's weights) carries a lot of the benefit. This matches the finding of the LoRA paper's own ablation that adapting more matrices at lower rank is better than one matrix at higher rank. It is one small model and one run each, so read it as a reason to try "all linear layers" first, not as a law. The frozen-weights test in [`tests/test_peft_methods.py`](tests/test_peft_methods.py) checks that one optimiser step changes only the new numbers (or only the biases for BitFit).

## Use it

With Hugging Face's `peft` library the same thing is a configuration object (optional, needs a download). `target_modules` names the linear layers, exactly like our `targets`:

```python
# no-run
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, config)
model.print_trainable_parameters()      # a fraction of a percent of the weights
# ... train ...
model = model.merge_and_unload()        # plain model with W + (alpha/r) B A
```

The arithmetic we checked in Step 3 is what `merge_and_unload` performs on every adapted layer. A quick cross-check of our layer against PyTorch's functional API, writing the LoRA forward pass as a single linear map with the merged weight:

```python
y_ref = torch.nn.functional.linear(x, base.weight + lora.delta_weight(), base.bias)
print("matches F.linear with merged weight:", torch.allclose(lora(x), y_ref, atol=1e-5))
```

Expected output:

```text
matches F.linear with merged weight: True
```

## Common mistakes

- **Forgetting to freeze the base.** If W₀ still has `requires_grad=True`, you are doing full fine-tuning plus LoRA and save nothing. Print the trainable-parameter count before training.
- **Initialising both A and B randomly.** The model then starts from a random perturbation of the pretrained weights and its first outputs are worse than the base model's. One of the two must be zero.
- **Changing r without thinking about α.** The update is scaled by α/r. Doubling r with α fixed halves the scale of each rank-one component; retune the learning rate or keep α/r constant.
- **Merging into a quantised base.** With QLoRA, W₀ is 4-bit. Adding B A to it and re-quantising loses precision; merge into a 16-bit copy of the base instead.
- **Expecting LoRA to stop forgetting.** It reduces how much the model can change, not which knowledge is kept. Measure performance on the old task too, as in Step 4.

## Summary

- LoRA: h = W₀x + (α/r) B A x, with W₀ frozen, A (r × d_in) random, B (d_out × r) zero, so training starts from the pretrained model.
- Trainable parameters r(d_in + d_out) instead of d_in·d_out; 2r/d for a square layer.
- rank(B A) ≤ r; merging W₀ + (α/r) B A is exact and removes all inference overhead.
- At step 0 only B receives gradient, because ∂L/∂A contains Bᵀ = 0.
- A bottleneck adapter (down-project, nonlinearity, up-project with a zero-initialised up layer, residual) costs 2dr + d + r parameters, starts as the identity and cannot be merged, so it adds inference cost; adapter sets can be swapped on one frozen base. 8-bit and paged optimizers cut the memory of Adam's state.
- QLoRA stores the frozen base in 4 bits; LoRA on all linear layers is the common recipe. LoRA trades some learning for less forgetting.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*. https://arxiv.org/abs/2106.09685
- Aghajanyan, A., Gupta, S., Zettlemoyer, L. (2021). Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning. *ACL 2021*. https://arxiv.org/abs/2012.13255
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *NeurIPS 2023*. https://arxiv.org/abs/2305.14314
- Biderman, D., et al. (2024). LoRA Learns Less and Forgets Less. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2405.09673
- Kalajdzievski, D. (2023). A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA. https://arxiv.org/abs/2312.03732
- Dettmers, T., Lewis, M., Shleifer, S., Zettlemoyer, L. (2022). 8-bit Optimizers via Block-wise Quantization. *ICLR 2022*. https://arxiv.org/abs/2110.02861
- Pfeiffer, J., et al. (2020). AdapterHub: A Framework for Adapting Transformers. *EMNLP 2020 (demos)*. https://arxiv.org/abs/2007.07779
- Zhang, R., et al. (2023). LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention. https://arxiv.org/abs/2303.16199
- Houlsby, N., et al. (2019). Parameter-Efficient Transfer Learning for NLP. *ICML 2019*. https://arxiv.org/abs/1902.00751
- Li, X. L., Liang, P. (2021). Prefix-Tuning: Optimizing Continuous Prompts for Generation. *ACL 2021*. https://arxiv.org/abs/2101.00190
- Lester, B., Al-Rfou, R., Constant, N. (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. *EMNLP 2021*. https://arxiv.org/abs/2104.08691
- Rajbhandari, S., Rasley, J., Ruwase, O., He, Y. (2020). ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. *SC20*. https://arxiv.org/abs/1910.02054
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Appendix E, parameter-efficient fine-tuning with LoRA.
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 12 (LoRA and QLoRA).
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 7, finetuning (memory math and PEFT).
- Liu, H., Tam, D., Muqeeth, M., Mohta, J., Huang, T., Bansal, M., Raffel, C. (2022). Few-shot parameter-efficient fine-tuning is better and cheaper than in-context learning (IA3). *NeurIPS 2022*. https://arxiv.org/abs/2205.05638
- Ben Zaken, E., Goldberg, Y., Ravfogel, S. (2022). BitFit: simple parameter-efficient fine-tuning for transformer-based masked language-models. *ACL 2022*. https://arxiv.org/abs/2106.10199
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 7 (PEFT techniques, LoRA configurations).
