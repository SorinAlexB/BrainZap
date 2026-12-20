# 12.25 Fine-tuning in practice: when, what it costs, and how

> Track: **Core** · Time: ~80 min · Prerequisites: [12.12 Instruction tuning](../12-instruction-tuning/README.md), [12.13 LoRA and PEFT](../13-lora-and-peft/README.md), [12.24 Dataset engineering](../24-dataset-engineering/README.md), [13.4 Retrieval-augmented generation](../../13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md)
>
> You will be able to: decide between prompting, retrieval and fine-tuning for a given problem, compute how much memory a full, LoRA or QLoRA fine-tune and a served model need, show catastrophic forgetting and reduce it with replay, prove that gradient accumulation gives the same gradient as a large batch, and mask the prompt out of the training loss.

**Origin.** The memory accounting of 16 bytes per parameter for mixed-precision Adam is from the ZeRO paper ([Rajbhandari et al. 2020](#references)), and the activation formula from [Korthikanti et al. 2022](#references). Catastrophic forgetting was named by [McCloskey and Cohen 1989](#references); replaying old examples against it goes back to [Robins 1995](#references). The comparison of fine-tuning and retrieval for adding knowledge is from [Ovadia et al. 2024](#references), and the observation that LoRA learns less and forgets less than full fine-tuning from [Biderman et al. 2024](#references). The overall decision order, prompt first, then retrieval, then fine-tuning, follows chapter 7 of [Huyen 2025](#references).

## Why this matters

Fine-tuning is the most expensive adaptation you can choose. It needs curated data, GPUs, an evaluation set, and a plan for re-training every time the base model is replaced. Teams often reach for it to fix problems that a better prompt or a retriever would fix in an afternoon, and then discover that the fine-tuned model has also lost skills it had before. Others avoid it when it is the right tool: a small fine-tuned model that follows one output format exactly can be cheaper and faster than a large prompted one. This chapter gives you the decision, the arithmetic of what it costs, and the four tactics that decide whether a fine-tune works.

## Intuition

Think of three levers, in the order you should pull them.

- **Prompting** changes what the model is asked. It is free to try, instant to change, and limited by what the model already knows and by the context length.
- **Retrieval (RAG)** changes what the model can read. It is the right lever when the model lacks *facts*: your documents, today's prices, a customer's history. Facts in a retriever can be updated without training, and an answer can cite them.
- **Fine-tuning** changes the weights. It is the right lever when the model lacks a *behaviour*: an output format, a tone, a domain's way of reasoning, or the skill of a large model packed into a smaller, cheaper one.

A short way to remember it: retrieval for knowledge, fine-tuning for form ([Huyen 2025](#references)). The two combine: a model fine-tuned to use retrieved context well, then given a retriever.

```mermaid
flowchart TD
  start([A model fails on your task]):::client --> p{"Tried a careful prompt<br/>and few-shot examples?"}
  p -->|"no"| doP[Improve the prompt first]:::service
  p -->|"yes"| k{"Is the failure missing<br/>or stale facts?"}
  k -->|"yes"| rag[Add retrieval]:::service
  k -->|"no: format, style,<br/>domain behaviour"| d{"At least a few hundred<br/>good examples?"}
  d -->|"no"| data[Collect and curate data]:::async
  d -->|"yes"| ft[Fine-tune, start with LoRA]:::service
  rag -->|"still wrong form"| d
  ft -.->|"old skills drop"| forget[Forgetting: mix in old data,<br/>lower the learning rate]:::risk
  ft -.->|"new base model ships"| redo[Re-train and re-evaluate]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

The cheap levers come first, and fine-tuning brings two ongoing costs (shown dashed): forgetting, and re-training whenever the base model changes.

| reason to fine-tune | reason not to |
| --- | --- |
| a strict output format or schema the model keeps breaking | the failure is missing facts: use retrieval |
| a style, tone or domain idiom that prompts do not hold | you have fewer than a few hundred good examples |
| a smaller model to cut latency and cost (distillation, [12.17](../17-distillation/README.md)) | you have no evaluation set to tell whether it helped |
| prompts so long that they dominate cost | the base model is replaced every few months and you cannot re-train |
| a skill that is hard to describe but easy to demonstrate | other skills of the model must not degrade and you cannot test them |

## The idea, precisely

**Training memory.** Training a model of N parameters with Adam keeps, for every *trainable* parameter: the weight, its gradient, Adam's two moments m and v (fp32, 4 bytes each), and, with mixed precision, an fp32 master copy of the weight that the update is applied to. In bf16 mixed precision that is

```text
2 (weight) + 2 (gradient) + 8 (Adam m, v) + 4 (fp32 master) = 16 bytes per trainable parameter
```

so a full fine-tune of a 7-billion-parameter model needs about 7e9 · 16 = 112 GB before a single activation is stored. Plain fp32 training also costs 4 + 4 + 8 = 16 bytes (no master copy, but 4-byte weights and gradients).

**LoRA** ([12.13](../13-lora-and-peft/README.md)) freezes the N base weights, so they cost only their storage, 2 bytes each in bf16, and trains n ≪ N adapter parameters at 16 bytes each. A rank-r adapter on a d_out × d_in matrix has r (d_in + d_out) parameters. **QLoRA** stores the frozen base in 4 bits (0.5 bytes per parameter, plus a small overhead for the quantisation constants that we ignore) and keeps the adapters in bf16.

**Activations.** The backward pass needs the intermediate values of the forward pass. For a transformer in 16-bit precision without recomputation, [Korthikanti et al. 2022](#references) count

```text
activation bytes per layer = s · b · h · (34 + 5 · a · s / h)
```

for sequence length s, batch size b, hidden size h and a attention heads. The second term is the attention matrix and grows with s². Activation checkpointing (also called gradient checkpointing) stores only each layer's input and recomputes the rest in the backward pass: memory falls to about s · b · h · 2 bytes per layer, and compute rises by about one extra forward pass.

**Inference memory.** Serving needs the weights and the KV cache ([12.18](../18-inference-optimization/README.md)):

```text
KV cache bytes = 2 · L · H_kv · d_head · s · b · bytes_per_value
```

for L layers, H_kv key-value heads of dimension d_head, s tokens and b sequences.

**Catastrophic forgetting.** Gradient descent on new data moves the weights wherever the new loss falls fastest. Nothing in that loss protects behaviour on the old data, so performance on the old task can collapse. Two effects add up: the shared features drift, and the output layer learns that the old outputs never occur. The simplest defence is **replay**: put a fraction ρ of old examples in every batch, so the loss being minimised is

```text
L = (1 − ρ) · L_new + ρ · L_old
```

A lower learning rate, fewer steps, and freezing most weights reduce the drift but also reduce how much is learned.

**Gradient accumulation.** With a mean-reduced loss, the gradient of a batch of B examples is the average of per-example gradients. Split the batch into k micro-batches of B/k, divide each micro-batch loss by k, and sum the gradients:

```text
∇ (1/B) Σᵢ ℓᵢ  =  Σⱼ (1/k) ∇ (1/(B/k)) Σ_{i ∈ batch j} ℓᵢ
```

Both sides are the same sum. You get the large-batch gradient with the memory of a small batch. The identity breaks for layers that compute statistics over the batch, such as batch normalisation.

**Prompt-loss masking.** An SFT example is a prompt followed by a response ([12.12](../12-instruction-tuning/README.md)). With weight wₜ on token t, the loss is Σ wₜ · ℓₜ / Σ wₜ. Setting wₜ = 0 on prompt tokens trains only on responses; a small positive *prompt-loss weight* keeps some signal from the prompt. Padding always has weight 0.

**Tactics that decide the result.** Learning rate (fine-tuning typically uses a smaller rate than pretraining for full fine-tunes and a larger one for LoRA), number of epochs (one to a few: more over-fits small data), batch size (with accumulation), and the data mixture (new data plus some general or old data against forgetting).

## Build it

All the code is in [`src/finetune_practice.py`](src/finetune_practice.py).

### Step 1: the memory budget of a 7B model

We use the shape of a 7-billion-parameter decoder (32 layers, hidden size 4,096, 32 heads, head dimension 128) and compare four ways to fine-tune it, with LoRA of rank 16 on the four attention matrices of every layer.

```python
import copy
import torch
from finetune_practice import *

torch.set_num_threads(1)
N = 7e9
n_lora = lora_params(4096, 4096, rank=16, n_matrices=4 * 32)
print(f"LoRA parameters: {n_lora:,} ({100 * n_lora / N:.2f} % of the model)")
plans = {
    "full, fp32":          training_memory(N, N, "fp32", mixed_precision=False),
    "full, bf16 mixed":    training_memory(N, N, "bf16"),
    "LoRA, bf16 base":     training_memory(N, n_lora, "bf16"),
    "QLoRA, 4-bit base":   training_memory(N, n_lora, "int4"),
}
print(f"{'plan':20s} {'weights':>8s} {'grads':>6s} {'Adam':>6s} {'master':>7s} {'total GB':>9s}")
for name, b in plans.items():
    g = b.gb()
    print(f"{name:20s} {g['weights']:8.1f} {g['gradients']:6.1f} {g['optimizer']:6.1f} {g['master']:7.1f} {g['total']:9.1f}")
act = transformer_activation_bytes(seq=2048, batch=1, hidden=4096, heads=32, layers=32)
print(f"activations, 2,048 tokens, no recomputation: {act / 1e9:.1f} GB")
print(f"activations with checkpointing (2 s b h per layer): {32 * 2048 * 4096 * 2 / 1e9:.2f} GB")
print(f"serving in bf16: weights {N * 2 / 1e9:.0f} GB + KV cache for 4,096 tokens "
      f"{kv_cache_bytes(32, 32, 128, 4096, 1) / 1e9:.1f} GB per sequence")
```

Expected output:

```text
LoRA parameters: 16,777,216 (0.24 % of the model)
plan                  weights  grads   Adam  master  total GB
full, fp32               28.0   28.0   56.0     0.0     112.0
full, bf16 mixed         14.0   14.0   56.0    28.0     112.0
LoRA, bf16 base          14.0    0.0    0.1     0.1      14.2
QLoRA, 4-bit base         3.5    0.0    0.1     0.1       3.8
activations, 2,048 tokens, no recomputation: 30.6 GB
activations with checkpointing (2 s b h per layer): 0.54 GB
serving in bf16: weights 14 GB + KV cache for 4,096 tokens 2.1 GB per sequence
```

Three things stand out. A full fine-tune needs more than a single 80 GB accelerator holds, which is why it is sharded across several ([14.5](../../14-ml-production/05-distributed-training/README.md)). LoRA drops the training state to almost nothing, but the frozen weights still cost 14 GB; QLoRA cuts those to 3.5 GB, which is how a 7B model is fine-tuned on one consumer GPU. And activations can be larger than everything else: at 2,048 tokens they are around 30 GB, and checkpointing brings them down to about half a gigabyte for one extra forward pass.

### Step 2: check the arithmetic against real tensors

Formulas are only useful if they are right. We take a small fp32 network, run one Adam step, and count the bytes PyTorch actually holds.

```python
xtr, xte, ytr, yte = digits_split(0)
net = make_net(0)
N_small = sum(p.numel() for p in net.parameters())
measured = measured_training_bytes(net, xtr[:32], ytr[:32])
predicted = training_memory(N_small, N_small, "fp32", mixed_precision=False)
print("parameters:", N_small)
print("measured: ", measured)
print("predicted:", {"weights": int(predicted.weights), "gradients": int(predicted.gradients), "optimizer": int(predicted.optimizer)})
lora_net = make_net(0)
adapters = add_lora(lora_net, rank=4)
m2 = measured_training_bytes(lora_net, xtr[:32], ytr[:32])
p2 = training_memory(N_small, n_trainable(lora_net), "fp32", mixed_precision=False)
print(f"LoRA r=4: {n_trainable(lora_net)} trainable; measured grads+Adam {m2['gradients'] + m2['optimizer']}, "
      f"predicted {int(p2.gradients + p2.optimizer)}")
```

Expected output:

```text
parameters: 8970
measured:  {'weights': 35880, 'gradients': 35880, 'optimizer': 71760}
predicted: {'weights': 35880, 'gradients': 35880, 'optimizer': 71760}
LoRA r=4: 1320 trainable; measured grads+Adam 15840, predicted 15840
```

The counts match to the byte: 16 bytes per trainable fp32 parameter, and with LoRA the gradient and optimizer bytes shrink in proportion to the trainable parameters while the weights stay. (The adapters add their own weights, which `measured` counts under weights.)

### Step 3: catastrophic forgetting

Our toy has two tasks on the digits data: task A is the digits 0 to 4, task B the digits 5 to 9. One network with ten outputs is trained on A, then fine-tuned on B alone. We report four accuracies: on A's test images over all ten classes, on A "within task" (prediction restricted to the classes 0 to 4, which tells us whether A's features survive regardless of the output bias), on B, and overall.

```python
A, B = range(5), range(5, 10)
xa, ya = subset(xtr, ytr, A); xb, yb = subset(xtr, ytr, B)
xat, yat = subset(xte, yte, A); xbt, ybt = subset(xte, yte, B)
base = train(make_net(0), xa, ya, steps=400, lr=3e-3)

def report(name, m):
    print(f"{name:26s} {accuracy(m, xat, yat):6.3f} {accuracy_within(m, xat, yat, A):9.3f} "
          f"{accuracy(m, xbt, ybt):6.3f} {accuracy(m, xte, yte):8.3f}")

print(f"{'model':26s} {'A':>6s} {'A within':>9s} {'B':>6s} {'overall':>8s}")
report("base (trained on A)", base)
for lr in (3e-4, 1e-3, 3e-3, 1e-2):
    report(f"fine-tuned on B, lr {lr:g}", train(copy.deepcopy(base), xb, yb, steps=300, lr=lr, seed=1))
```

Expected output:

```text
model                           A  A within      B  overall
base (trained on A)         0.992     0.992  0.000    0.497
fine-tuned on B, lr 0.0003  0.872     0.925  0.320    0.597
fine-tuned on B, lr 0.001   0.011     0.922  0.869    0.439
fine-tuned on B, lr 0.003   0.000     0.619  0.981    0.490
fine-tuned on B, lr 0.01    0.000     0.417  0.981    0.490
```

This is the trade-off in one table. A small learning rate barely learns B and keeps A; a large one learns B and erases A entirely. Even at 1e-3, where A's features are still largely intact (the within-task column), the overall accuracy on A is near zero: the output layer has learned that the classes 0 to 4 never occur. At the highest rates the features themselves are damaged too.

### Step 4: what reduces forgetting

We compare remedies: train only the output layer, LoRA on every layer, replay a fraction of each batch from task A, and LoRA with replay. Full fine-tunes use the learning rate 1e-3 from step 3; LoRA uses 1e-2, because adapters starting at zero need a larger rate to learn anything in 300 steps (a common rule for LoRA). Training on both tasks together is the upper bound, but it needs all the old data and a full re-train.

```python
m = copy.deepcopy(base)
report("head only", train(m, xb, yb, 300, 1e-3, seed=1, params=head_only(m)))
m = copy.deepcopy(base)
report("LoRA r=4, lr 1e-2", train(m, xb, yb, 300, 1e-2, seed=1, params=add_lora(m, 4, alpha=4)))
for frac in (0.1, 0.25, 0.5):
    report(f"replay {frac:.0%} of batch", train(copy.deepcopy(base), xb, yb, 300, 1e-3, seed=1,
                                             replay=(xa, ya), replay_frac=frac))
m = copy.deepcopy(base)
report("LoRA + replay 25%", train(m, xb, yb, 300, 1e-2, seed=1, params=add_lora(m, 4, alpha=4),
                                  replay=(xa, ya), replay_frac=0.25))
report("joint training (A + B)", train(make_net(0), xtr, ytr, 700, 3e-3))
```

Expected output:

```text
head only                   0.508     0.994  0.487    0.498
LoRA r=4, lr 1e-2           0.000     0.364  0.699    0.349
replay 10% of batch         0.803     0.978  0.875    0.839
replay 25% of batch         0.917     0.992  0.864    0.890
replay 50% of batch         0.956     0.992  0.811    0.883
LoRA + replay 25%           0.906     0.983  0.891    0.898
joint training (A + B)      0.972     0.986  0.967    0.969
```

Freezing everything but the head keeps A's features perfectly (within-task stays near the base) but cannot learn B with features built for A. LoRA, in a network this small, is not much of a constraint (rank 4 of a 64-wide layer): at the rate it needs, it damages A's features more than the full fine-tune at 1e-3 and learns B less well. The finding that LoRA forgets less comes from billion-parameter models where the rank is a tiny fraction of the width ([Biderman et al. 2024](#references)). Replay is what works here: a quarter of each batch from the old task keeps A above 0.9 while B reaches about 0.86, and it combines with LoRA. More replay protects A further and slows B. This is why practitioners mix general instruction data into a domain fine-tune.

### Step 5: gradient accumulation gives the large-batch gradient

```python
net = make_net(0)
g_full = grads_full_batch(net, xtr[:64], ytr[:64])
for k in (2, 4, 8):
    g_acc = grads_accumulated(net, xtr[:64], ytr[:64], micro=k)
    print(f"{k} micro-batches of {64 // k}: max difference {(g_full - g_acc).abs().max().item():.1e}")
model_wrong = make_net(0)
model_wrong.zero_grad()
for xbch, ybch in zip(xtr[:64].chunk(4), ytr[:64].chunk(4)):
    torch.nn.functional.cross_entropy(model_wrong(xbch), ybch).backward()     # forgot to divide by 4
g_wrong = torch.cat([p.grad.flatten() for p in model_wrong.parameters()])
print(f"without dividing by k: ratio to the true gradient {(g_wrong.norm() / g_full.norm()).item():.2f}")
```

Expected output:

```text
2 micro-batches of 32: max difference 7.5e-09
4 micro-batches of 16: max difference 9.3e-09
8 micro-batches of 8: max difference 1.1e-08
without dividing by k: ratio to the true gradient 4.00
```

Up to float rounding, the accumulated gradient equals the full-batch gradient. Forgetting the division by k multiplies the gradient by k, which with Adam is mostly harmless (Adam normalises the step size) but with SGD silently raises the learning rate k times.

### Step 6: train on the response, not the prompt

Two toy SFT sequences share a vocabulary of 6 tokens. The first 3 targets of row 0 and the first 2 of row 1 belong to the prompt; row 1 has one padding position.

```python
torch.manual_seed(0)
logits = torch.randn(2, 6, 6)
targets = torch.tensor([[1, 2, 3, 4, 5, 0], [2, 2, 1, 3, 4, IGNORE]])
plen = torch.tensor([3, 2])
for w in (0.0, 0.1, 1.0):
    weights = mask_prompt(targets, plen, prompt_weight=w)
    print(f"prompt weight {w}: weights row 0 {[round(v, 2) for v in weights[0].tolist()]}, loss {weighted_lm_loss(logits, targets, weights).item():.4f}")
masked = targets.clone()
masked[0, :3] = IGNORE
masked[1, :2] = IGNORE
ref = torch.nn.functional.cross_entropy(logits.reshape(-1, 6), masked.reshape(-1), ignore_index=IGNORE)
print(f"PyTorch with ignore_index on the prompt: {ref.item():.4f}")
```

Expected output:

```text
prompt weight 0.0: weights row 0 [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], loss 1.4298
prompt weight 0.1: weights row 0 [0.1, 0.1, 0.1, 1.0, 1.0, 1.0], loss 1.4809
prompt weight 1.0: weights row 0 [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], loss 1.7320
PyTorch with ignore_index on the prompt: 1.4298
```

With weight 0, our loss equals PyTorch's `cross_entropy` with the prompt targets set to the ignore index, which is how training libraries implement "completion-only" loss. With weight 1 every non-padding token counts. Training on prompts can help when prompts are long and in-domain, and hurts when the model learns to imitate user typos and instructions instead of answers; a small weight is a compromise some teams use.

### Step 7: the decision as code

```python
cases = {
    "support bot must quote the latest policy":    dict(needs_new_knowledge=True,  needs_format_or_style=False, prompt_and_rag_tried=True,  has_examples=50,   latency_or_cost_bound=False),
    "extract 30 fields as strict JSON, 2k examples": dict(needs_new_knowledge=False, needs_format_or_style=True,  prompt_and_rag_tried=True,  has_examples=2000, latency_or_cost_bound=True),
    "new idea, nothing tried yet":                   dict(needs_new_knowledge=False, needs_format_or_style=True,  prompt_and_rag_tried=False, has_examples=0,    latency_or_cost_bound=False),
    "legal tone + cite current statutes, 800 ex.":   dict(needs_new_knowledge=True,  needs_format_or_style=True,  prompt_and_rag_tried=True,  has_examples=800,  latency_or_cost_bound=False),
    "domain style, but only 40 examples":            dict(needs_new_knowledge=False, needs_format_or_style=True,  prompt_and_rag_tried=True,  has_examples=40,   latency_or_cost_bound=False),
}
for name, c in cases.items():
    print(f"{name:48s} -> {should_finetune(**c)}")
```

Expected output:

```text
support bot must quote the latest policy         -> RAG
extract 30 fields as strict JSON, 2k examples    -> fine-tune
new idea, nothing tried yet                      -> prompt first
legal tone + cite current statutes, 800 ex.      -> fine-tune + RAG
domain style, but only 40 examples               -> collect data
```

The rule is crude on purpose, and real decisions weigh more factors, but it encodes the order that saves the most wasted effort: cheap levers first, facts to retrieval, behaviour to fine-tuning, and no fine-tune without data.

## Use it

Activation checkpointing is built into PyTorch as `torch.utils.checkpoint.checkpoint`. It trades compute for memory and must not change the gradient. We check that.

```python
from torch.utils.checkpoint import checkpoint

net = make_net(0)
x, y = xtr[:64], ytr[:64]
g_plain = grads_full_batch(net, x, y)
net.zero_grad()
h = checkpoint(net[:4], x, use_reentrant=False)       # body: activations recomputed in backward
torch.nn.functional.cross_entropy(net[4](h), y).backward()
g_ckpt = torch.cat([p.grad.flatten() for p in net.parameters()])
print(f"max gradient difference with checkpointing: {(g_plain - g_ckpt).abs().max().item():.1e}")
```

Expected output:

```text
max gradient difference with checkpointing: 0.0e+00
```

For real language models, the Hugging Face `peft` and `trl` libraries implement LoRA, QLoRA and completion-only SFT. A sketch of the usual configuration, not run because it downloads a model and needs a GPU (argument names change between versions):

```python
# no-run
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
args = SFTConfig(learning_rate=2e-4, num_train_epochs=2, per_device_train_batch_size=4,
                 gradient_accumulation_steps=8, gradient_checkpointing=True, bf16=True,
                 completion_only_loss=True)          # mask the prompt out of the loss
trainer = SFTTrainer(model="your-org/base-7b", train_dataset=mixed_data, args=args, peft_config=lora)
trainer.train()
```

`gradient_accumulation_steps=8` with a per-device batch of 4 gives an effective batch of 32, and `mixed_data` should already contain some general or earlier-task data against forgetting.

## Common mistakes

- **Fine-tuning to add facts.** Knowledge put into weights is hard to update, hard to cite and, in [Ovadia et al. 2024](#references), retrieval injected new knowledge better than fine-tuning. Use retrieval for facts and fine-tune for behaviour.
- **Budgeting only for the weights.** A 7B model is 14 GB in bf16, but a full fine-tune needs over 100 GB of training state and tens of GB of activations. Add the four terms before you rent hardware.
- **Measuring only the new task.** Forgetting is invisible on the new task's evaluation set. Keep a regression set of what the model did well before, and run it after every fine-tune.
- **Fine-tuning on the new data alone.** Without replay, the output distribution shifts toward the new data. Mix in old or general data, and lower the learning rate if the old skills still drop.
- **Accumulating without dividing.** Summing micro-batch losses without dividing by the number of micro-batches multiplies the gradient; with SGD that silently multiplies the learning rate.
- **Training on the prompt by accident.** Most SFT data has long prompts and short answers; without masking, most of the gradient goes into predicting the prompt.

## Summary

- Pull the levers in order: prompt, then retrieval for missing facts, then fine-tuning for missing behaviour, and only with data and an evaluation set.
- Mixed-precision Adam costs 16 bytes per trainable parameter (112 GB for a full 7B fine-tune); LoRA keeps only the frozen weights (14 GB in bf16, 3.5 GB in 4 bits with QLoRA) plus a tiny training state; activations need s·b·h·(34 + 5as/h) bytes per layer unless checkpointed.
- Fine-tuning on new data alone causes catastrophic forgetting through drifting features and a biased output layer; replaying a fraction of old data is the simplest and most effective defence.
- Gradient accumulation with each micro-batch loss divided by k gives exactly the large-batch gradient.
- Prompt-loss masking trains only on responses; it equals cross-entropy with the prompt targets set to the ignore index.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 7 (finetuning: when to finetune, memory bottlenecks, finetuning techniques and tactics).
- Rajbhandari, S., Rasley, J., Ruwase, O., He, Y. (2020). ZeRO: memory optimizations toward training trillion parameter models. *SC20*. https://arxiv.org/abs/1910.02054
- Korthikanti, V., Casper, J., Lym, S., et al. (2022). Reducing activation recomputation in large transformer models. https://arxiv.org/abs/2205.05198
- McCloskey, M., Cohen, N. J. (1989). Catastrophic interference in connectionist networks: the sequential learning problem. *Psychology of Learning and Motivation*, 24, 109-165. https://doi.org/10.1016/S0079-7421(08)60536-8
- Robins, A. (1995). Catastrophic forgetting, rehearsal and pseudorehearsal. *Connection Science*, 7(2), 123-146. https://doi.org/10.1080/09540099550039318
- Ovadia, O., Brief, M., Mishaeli, M., Elisha, O. (2024). Fine-tuning or retrieval? Comparing knowledge injection in LLMs. *EMNLP 2024*. https://arxiv.org/abs/2312.05934
- Biderman, D., Portes, J., Ortiz, J. J. G., et al. (2024). LoRA learns less and forgets less. *TMLR*. https://arxiv.org/abs/2405.09673
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). QLoRA: efficient finetuning of quantized LLMs. *NeurIPS 2023*. https://arxiv.org/abs/2305.14314
- Chen, T., Xu, B., Zhang, C., Guestrin, C. (2016). Training deep nets with sublinear memory cost. https://arxiv.org/abs/1604.06174
