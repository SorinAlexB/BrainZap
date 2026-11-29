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

### Other parameter-efficient methods

| Method | What is trained | Inference cost |
| --- | --- | --- |
| Adapters (Houlsby et al. 2019) | small bottleneck MLPs inserted after sublayers | extra layers at every step |
| Prefix tuning (Li and Liang 2021) | learned key/value vectors prepended at every layer | longer effective context |
| Prompt tuning (Lester et al. 2021) | learned embeddings prepended to the input | longer input |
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
- QLoRA stores the frozen base in 4 bits; LoRA on all linear layers is the common recipe. LoRA trades some learning for less forgetting.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*. https://arxiv.org/abs/2106.09685
- Aghajanyan, A., Gupta, S., Zettlemoyer, L. (2021). Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning. *ACL 2021*. https://arxiv.org/abs/2012.13255
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *NeurIPS 2023*. https://arxiv.org/abs/2305.14314
- Biderman, D., et al. (2024). LoRA Learns Less and Forgets Less. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2405.09673
- Kalajdzievski, D. (2023). A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA. https://arxiv.org/abs/2312.03732
- Houlsby, N., et al. (2019). Parameter-Efficient Transfer Learning for NLP. *ICML 2019*. https://arxiv.org/abs/1902.00751
- Li, X. L., Liang, P. (2021). Prefix-Tuning: Optimizing Continuous Prompts for Generation. *ACL 2021*. https://arxiv.org/abs/2101.00190
- Lester, B., Al-Rfou, R., Constant, N. (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. *EMNLP 2021*. https://arxiv.org/abs/2104.08691
- Rajbhandari, S., Rasley, J., Ruwase, O., He, Y. (2020). ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. *SC20*. https://arxiv.org/abs/1910.02054
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Appendix E, parameter-efficient fine-tuning with LoRA.
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 12 (LoRA and QLoRA).
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 7, finetuning (memory math and PEFT).
