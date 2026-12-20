"""Fine-tuning in practice: memory budgets, forgetting, replay, gradient accumulation, prompt-loss masking."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "int8": 1.0, "int4": 0.5}


# ---------------------------------------------------------------- memory budget
@dataclass
class MemoryBudget:
    """Bytes needed to fine-tune or serve a model, split by what holds them."""
    weights: float
    gradients: float
    optimizer: float
    master: float
    activations: float

    @property
    def total(self) -> float:
        return self.weights + self.gradients + self.optimizer + self.master + self.activations

    def gb(self) -> dict[str, float]:
        """Every field and the total in gigabytes (1e9 bytes), rounded to 0.1."""
        d = {k: getattr(self, k) for k in ("weights", "gradients", "optimizer", "master", "activations")}
        d["total"] = self.total
        return {k: round(v / 1e9, 1) for k, v in d.items()}


def training_memory(n_params: float, n_trainable: float, weight_dtype: str = "bf16",
                    mixed_precision: bool = True, activations: float = 0.0) -> MemoryBudget:
    """Memory to train with Adam.

    Frozen and trainable weights are stored in `weight_dtype`. Each trainable parameter also has a gradient
    (same dtype as the weights it belongs to, or bf16 when the frozen base is quantised), two fp32 Adam moments,
    and, with mixed precision, an fp32 master copy.
    """
    w = n_params * BYTES[weight_dtype]
    grad_dtype = weight_dtype if weight_dtype in ("fp32", "fp16", "bf16") else "bf16"
    if weight_dtype in ("int8", "int4"):
        # the trainable (adapter) weights are kept in bf16 next to the quantised base
        w += n_trainable * BYTES["bf16"]
    g = n_trainable * BYTES[grad_dtype]
    opt = n_trainable * 2 * 4.0
    master = n_trainable * 4.0 if (mixed_precision and grad_dtype != "fp32") else 0.0
    return MemoryBudget(w, g, opt, master, activations)


def transformer_activation_bytes(seq: int, batch: int, hidden: int, heads: int, layers: int) -> float:
    """Activation memory of a transformer in 16-bit, no recomputation (Korthikanti et al. 2022):
    s b h (34 + 5 a s / h) bytes per layer."""
    return layers * seq * batch * hidden * (34 + 5 * heads * seq / hidden)


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, seq: int, batch: int, dtype: str = "bf16") -> float:
    """Keys and values for every layer, head and position: 2 * L * H_kv * d * s * b * bytes."""
    return 2 * layers * kv_heads * head_dim * seq * batch * BYTES[dtype]


def lora_params(d_in: int, d_out: int, rank: int, n_matrices: int) -> int:
    """Trainable parameters of rank-r LoRA on n matrices of shape d_out x d_in: r (d_in + d_out) each."""
    return n_matrices * rank * (d_in + d_out)


def measured_training_bytes(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict[str, int]:
    """Run one Adam step and count the bytes actually held by weights, gradients and optimizer state."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    nbytes = lambda t: t.numel() * t.element_size()
    weights = sum(nbytes(p) for p in model.parameters())
    grads = sum(nbytes(p.grad) for p in model.parameters() if p.grad is not None)
    state = sum(nbytes(v) for s in opt.state.values() for v in s.values() if torch.is_tensor(v) and v.dim() > 0)
    return {"weights": weights, "gradients": grads, "optimizer": state}


# ---------------------------------------------------------------- the toy: digits 0-4, then 5-9
def digits_split(seed: int = 0):
    """Digits scaled to [0, 1], 60/40 split, as float32 tensors."""
    X, y = load_digits(return_X_y=True)
    xtr, xte, ytr, yte = train_test_split(X / 16.0, y, test_size=0.4, random_state=seed, stratify=y)
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    return f(xtr), f(xte), torch.tensor(ytr), torch.tensor(yte)


def make_net(seed: int = 0, hidden: int = 64) -> nn.Sequential:
    """A 64-hidden-hidden-10 MLP; body = layers 0-3, head = layer 4."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def subset(x: torch.Tensor, y: torch.Tensor, classes) -> tuple[torch.Tensor, torch.Tensor]:
    m = torch.isin(y, torch.tensor(list(classes)))
    return x[m], y[m]


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float, seed: int = 0,
          batch: int = 32, params=None, replay: tuple[torch.Tensor, torch.Tensor] | None = None,
          replay_frac: float = 0.0) -> nn.Module:
    """Adam on mini-batches. With `replay`, a fraction of every batch is drawn from the old data."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr)
    n_old = int(round(batch * replay_frac)) if replay is not None else 0
    for _ in range(steps):
        idx = torch.randint(0, len(x), (batch - n_old,), generator=g)
        xb, yb = x[idx], y[idx]
        if n_old:
            j = torch.randint(0, len(replay[0]), (n_old,), generator=g)
            xb, yb = torch.cat([xb, replay[0][j]]), torch.cat([yb, replay[1][j]])
        opt.zero_grad()
        nn.functional.cross_entropy(model(xb), yb).backward()
        opt.step()
    return model


def head_only(model: nn.Sequential) -> list[nn.Parameter]:
    """Freeze the body and return the head's parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model[-1].parameters():
        p.requires_grad_(True)
    return list(model[-1].parameters())


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable rank-r update (alpha / r) B A, with B initialised to zero."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float = 1.0, seed: int = 0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter(torch.randn(rank, base.in_features, generator=g) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


def add_lora(model: nn.Sequential, rank: int, alpha: float = 1.0) -> list[nn.Parameter]:
    """Wrap every Linear in place with LoRA and return the trainable adapter parameters."""
    params = []
    for i, m in enumerate(model):
        if isinstance(m, nn.Linear):
            model[i] = LoRALinear(m, rank, alpha, seed=i)
            params += [model[i].A, model[i].B]
    return params


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- gradient accumulation
def grads_full_batch(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Flattened gradient of the mean loss over the whole batch."""
    model.zero_grad()
    nn.functional.cross_entropy(model(x), y).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def grads_accumulated(model: nn.Module, x: torch.Tensor, y: torch.Tensor, micro: int) -> torch.Tensor:
    """Same gradient from `micro` equal micro-batches: each loss is divided by the number of micro-batches."""
    model.zero_grad()
    for xb, yb in zip(x.chunk(micro), y.chunk(micro)):
        (nn.functional.cross_entropy(model(xb), yb) / micro).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


# ---------------------------------------------------------------- prompt-loss masking
IGNORE = -100


def mask_prompt(targets: torch.Tensor, prompt_len: torch.Tensor, prompt_weight: float = 0.0) -> torch.Tensor:
    """Per-token weights: `prompt_weight` for the first prompt_len[i] targets of row i, 1 for the response,
    0 for padding (targets equal to IGNORE)."""
    pos = torch.arange(targets.shape[1]).unsqueeze(0)
    w = torch.where(pos < prompt_len.unsqueeze(1), prompt_weight, 1.0)
    return torch.where(targets == IGNORE, 0.0, w)


def weighted_lm_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Cross-entropy per token, weighted, averaged over the total weight."""
    safe = targets.clamp(min=0)
    nll = -torch.log_softmax(logits, -1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return (nll * weights).sum() / weights.sum()


# ---------------------------------------------------------------- the decision
def should_finetune(needs_new_knowledge: bool, needs_format_or_style: bool, prompt_and_rag_tried: bool,
                    has_examples: int, latency_or_cost_bound: bool) -> str:
    """A rule of thumb that follows the order prompt -> RAG -> fine-tune. Returns a short recommendation."""
    if not prompt_and_rag_tried:
        return "prompt first"
    if needs_new_knowledge and not needs_format_or_style:
        return "RAG"
    if has_examples < 100:
        return "collect data"
    if needs_format_or_style or latency_or_cost_bound:
        return "fine-tune" + (" + RAG" if needs_new_knowledge else "")
    return "RAG"


def accuracy_within(model: nn.Module, x: torch.Tensor, y: torch.Tensor, classes) -> float:
    """Accuracy when the prediction is restricted to `classes` (the logits of other classes are ignored).
    Measures whether the features for an old task survive, separately from the head's bias toward new classes."""
    cl = torch.tensor(list(classes))
    with torch.no_grad():
        pred = cl[model(x)[:, cl].argmax(1)]
    return (pred == y).float().mean().item()
