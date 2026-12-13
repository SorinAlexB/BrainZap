"""Model merging: averaging, task vectors, SLERP, TIES, DARE, depth up-scaling and LoRA concatenation (chapter 12.23).

Models are small MLPs on the bundled digits data, so every experiment runs in seconds. A *task* is a
subset of the ten digit classes. Parameters are handled as one flat vector per model.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.nn.utils import parameters_to_vector, vector_to_parameters


# ------------------------------------------------------------------ data and models

N_CLASSES = 10
AUX = 10          # index of an auxiliary output unit used only to pretrain the base model


def digits_data(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train/test split of the 1,797 digit images, pixels scaled to [0, 1]."""
    d = load_digits()
    x = torch.tensor(d.data / 16.0, dtype=torch.float32)
    y = torch.tensor(d.target)
    xtr, xte, ytr, yte = train_test_split(x.numpy(), y.numpy(), test_size=0.4, random_state=seed, stratify=y.numpy())
    return torch.tensor(xtr), torch.tensor(xte), torch.tensor(ytr), torch.tensor(yte)


def make_mlp(seed: int, hidden: int = 128) -> nn.Sequential:
    """64 -> hidden -> 11 outputs: one sigmoid unit per digit class (0-9) plus an auxiliary unit (10)."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, N_CLASSES + 1))


def subset(x: torch.Tensor, y: torch.Tensor, classes: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    m = torch.isin(y, torch.tensor(classes))
    return x[m], y[m]


def train_units(model: nn.Module, x: torch.Tensor, y: torch.Tensor, units: tuple[int, ...], steps: int, lr: float,
                seed: int = 0, batch: int = 64, hidden_lr_scale: float = 1.0) -> nn.Module:
    """Mini-batch Adam on a sigmoid (one-vs-rest) loss over the chosen class units only: unit c learns
    "is this a c?" and the units that are not listed receive no gradient. `hidden_lr_scale` < 1 slows the first layer
relative to the readout, which keeps the fine-tune close to the base. Returns the model."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([{"params": model[0].parameters(), "lr": lr * hidden_lr_scale},
                            {"params": model[2].parameters(), "lr": lr}])
    u = torch.tensor(units)
    for _ in range(steps):
        ix = torch.randint(len(x), (batch,), generator=g)
        loss = F.binary_cross_entropy_with_logits(model(x[ix])[:, u], (y[ix][:, None] == u[None, :]).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def pretrain_base(seed: int = 0, steps: int = 60, lr: float = 3e-3, hidden: int = 128) -> nn.Module:
    """A base model that has learned features but no digit classifier: it is trained to tell odd digits from even
    ones on the auxiliary unit, and the ten class units stay at tiny random values, so the base is at chance on digits."""
    xtr, _, ytr, _ = digits_data()
    m = make_mlp(seed, hidden)
    g = torch.Generator().manual_seed(seed)
    tiny = torch.randn(N_CLASSES, hidden, generator=g) * 1e-3          # near zero, but not tied: chance-level accuracy
    with torch.no_grad():
        m[2].weight[:N_CLASSES] = tiny
        m[2].bias[:N_CLASSES] = 0.0
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(steps):
        ix = torch.randint(len(xtr), (64,), generator=g)
        loss = F.binary_cross_entropy_with_logits(m(xtr[ix])[:, AUX], (ytr[ix] % 2).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():                      # the class units stay untrained during pretraining
            m[2].weight[:N_CLASSES] = tiny
            m[2].bias[:N_CLASSES] = 0.0
    return m


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """Share of examples whose largest class unit (out of the ten) is the true class."""
    return (model(x)[:, :N_CLASSES].argmax(-1) == y).float().mean().item()


@torch.no_grad()
def loss_of(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean one-vs-rest cross-entropy over the ten class units."""
    return F.binary_cross_entropy_with_logits(model(x)[:, :N_CLASSES],
                                              (y[:, None] == torch.arange(N_CLASSES)[None, :]).float()).item()


def task_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, classes: tuple[int, ...]) -> float:
    """Accuracy on the test examples of one task's classes, with all ten units competing."""
    return accuracy(model, *subset(x, y, classes))


# ------------------------------------------------------------------ flat parameter vectors

def flat(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector(model.parameters()).detach().clone()


def with_flat(template: nn.Module, vec: torch.Tensor) -> nn.Module:
    """A copy of `template` whose parameters are set from a flat vector."""
    m = copy.deepcopy(template)
    vector_to_parameters(vec.clone(), m.parameters())
    return m


def task_vector(finetuned: nn.Module, base: nn.Module) -> torch.Tensor:
    """tau = theta_finetuned - theta_base."""
    return flat(finetuned) - flat(base)


def apply_vectors(base: nn.Module, vectors: list[torch.Tensor], lambdas: float | list[float]) -> nn.Module:
    """theta_base + sum_i lambda_i tau_i."""
    lam = [lambdas] * len(vectors) if isinstance(lambdas, float | int) else lambdas
    return with_flat(base, flat(base) + sum(l * v for l, v in zip(lam, vectors)))


def average(models: list[nn.Module]) -> nn.Module:
    """Uniform weight average (a model soup when the models share a pretrained starting point)."""
    return with_flat(models[0], torch.stack([flat(m) for m in models]).mean(0))


@torch.no_grad()
def interpolation_losses(a: nn.Module, b: nn.Module, x: torch.Tensor, y: torch.Tensor, n: int = 11) -> list[float]:
    """Loss of (1 - t) theta_a + t theta_b for t in [0, 1]."""
    va, vb = flat(a), flat(b)
    return [loss_of(with_flat(a, (1 - t) * va + t * vb), x, y) for t in np.linspace(0, 1, n)]


# ------------------------------------------------------------------ SLERP

def slerp(t: float, a: torch.Tensor, b: torch.Tensor, parallel_tol: float = 0.9995) -> torch.Tensor:
    """Spherical interpolation between two tensors treated as vectors: the point at fraction t along the arc.

    sin((1-t)w)/sin(w) a + sin(t w)/sin(w) b, with w the angle between a and b. When the two are nearly
    parallel (|cos w| above parallel_tol) sin(w) is tiny and the formula is unstable, so the function
    falls back to linear interpolation, which is the limit of slerp as w -> 0."""
    na, nb = a.norm(), b.norm()
    if na == 0 or nb == 0:
        return (1 - t) * a + t * b
    cos = torch.clamp((a * b).sum() / (na * nb), -1.0, 1.0)
    if cos.abs() > parallel_tol:
        return (1 - t) * a + t * b
    w = torch.acos(cos)
    return (torch.sin((1 - t) * w) * a + torch.sin(t * w) * b) / torch.sin(w)


def slerp_models(t: float, a: nn.Module, b: nn.Module) -> nn.Module:
    """SLERP applied separately to every parameter tensor of two models with the same architecture."""
    out = copy.deepcopy(a)
    with torch.no_grad():
        for pa, pb, po in zip(a.parameters(), b.parameters(), out.parameters()):
            po.copy_(slerp(t, pa.detach(), pb.detach()).reshape(pa.shape))
    return out


# ------------------------------------------------------------------ TIES and DARE

def trim(v: torch.Tensor, keep: float) -> torch.Tensor:
    """Keep the `keep` fraction of entries with the largest magnitude, zero the rest."""
    k = max(1, int(round(keep * v.numel())))
    thresh = v.abs().kthvalue(v.numel() - k + 1).values
    return torch.where(v.abs() >= thresh, v, torch.zeros_like(v))


def ties_merge(vectors: list[torch.Tensor], keep: float = 0.2) -> torch.Tensor:
    """TIES: (1) trim each vector to its top-`keep` magnitudes; (2) elect for every entry the sign with the larger
    total mass; (3) average, per entry, only the vectors that agree with the elected sign (disjoint mean)."""
    trimmed = torch.stack([trim(v, keep) for v in vectors])
    sign = torch.sign(trimmed.sum(0))                       # sign of the total mass (zero if exactly balanced)
    agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
    count = agree.sum(0).clamp(min=1)
    return (trimmed * agree).sum(0) / count


def dare(v: torch.Tensor, p: float, generator: torch.Generator) -> torch.Tensor:
    """DARE: drop each entry with probability p and rescale the survivors by 1 / (1 - p)."""
    mask = torch.rand(v.shape, generator=generator) >= p
    return v * mask / (1.0 - p)


def interference(vectors: list[torch.Tensor]) -> float:
    """Share of entries (among those any vector touches) where the vectors disagree in sign."""
    s = torch.stack([torch.sign(v) for v in vectors])
    touched = (s != 0).any(0)
    conflict = ((s > 0).any(0) & (s < 0).any(0))
    return (conflict.sum() / touched.sum().clamp(min=1)).item()


# ------------------------------------------------------------------ depth up-scaling

def depth_upscale(blocks: list[nn.Module], drop: int) -> list[nn.Module]:
    """SOLAR-style stacking: copy the block list; remove the last `drop` blocks of the first copy and the first
    `drop` blocks of the second; concatenate. n blocks become 2 (n - drop)."""
    first = [copy.deepcopy(b) for b in blocks[:len(blocks) - drop]]
    second = [copy.deepcopy(b) for b in blocks[drop:]]
    return first + second


# ------------------------------------------------------------------ LoRA concatenation

def lora_delta(B: torch.Tensor, A: torch.Tensor, alpha: float) -> torch.Tensor:
    """The update (alpha / r) B A of one LoRA pair, B (out, r), A (r, in)."""
    return (alpha / B.shape[1]) * (B @ A)


def concat_lora(B1: torch.Tensor, A1: torch.Tensor, alpha1: float,
                B2: torch.Tensor, A2: torch.Tensor, alpha2: float) -> tuple[torch.Tensor, torch.Tensor]:
    """One adapter of rank r1 + r2 with scaling 1 whose update equals the sum of the two updates.

    B = [s1 B1, s2 B2] (out, r1 + r2), A = [A1; A2] (r1 + r2, in), with s_i = alpha_i / r_i."""
    s1, s2 = alpha1 / B1.shape[1], alpha2 / B2.shape[1]
    return torch.cat([s1 * B1, s2 * B2], dim=1), torch.cat([A1, A2], dim=0)



# ------------------------------------------------------------------ comparisons and diagnostics

def barrier(path_losses: list[float]) -> float:
    """Largest loss along the path above the worse endpoint (negative or zero means no barrier)."""
    return max(path_losses) - max(path_losses[0], path_losses[-1])


@torch.no_grad()
def ensemble_accuracy(models: list[nn.Module], x: torch.Tensor, y: torch.Tensor) -> float:
    """Accuracy of the average of the models' ten class logits (cost: every model runs on every input)."""
    logits = torch.stack([m(x)[:, :N_CLASSES] for m in models]).mean(0)
    return (logits.argmax(-1) == y).float().mean().item()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a @ b / (a.norm() * b.norm())).item()


# ------------------------------------------------------------------ depth up-scaling of a GPT and MoE upcycling

def stack_gpt(model, drop: int):
    """Depth up-scaling of a TinyGPT (chapter 12.13's model): a new model with 2 * (n - drop) blocks built from
    copies of the blocks of `model`, embeddings and output layers copied unchanged."""
    from lora_gpt import GPTConfig, TinyGPT
    cfg = copy.copy(model.cfg)
    cfg.n_layer = 2 * (len(model.blocks) - drop)
    new = TinyGPT(cfg)
    new.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("blocks.")}, strict=False)
    for i, blk in enumerate(depth_upscale(list(model.blocks), drop)):
        new.blocks[i] = blk
    return new


class UpcycledFFN(nn.Module):
    """A mixture of experts built from a dense feed-forward block: every expert starts as a copy of it, the router
    is new, and each token is sent to its top-k experts with the gate weights renormalised over those k.
    Because the experts are identical, the output equals the dense block's at initialisation, for any router."""

    def __init__(self, dense: nn.Module, d_model: int, n_experts: int, top_k: int, seed: int = 0) -> None:
        super().__init__()
        self.experts = nn.ModuleList(copy.deepcopy(dense) for _ in range(n_experts))
        g = torch.Generator().manual_seed(seed)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        with torch.no_grad():
            self.router.weight.copy_(torch.randn(n_experts, d_model, generator=g) * 0.1)
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.softmax(self.router(x), dim=-1)
        top_w, top_i = gates.topk(self.top_k, dim=-1)
        top_w = top_w / top_w.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for slot in range(self.top_k):
            for e, expert in enumerate(self.experts):
                sel = top_i[..., slot] == e
                if sel.any():
                    out[sel] += top_w[..., slot][sel].unsqueeze(-1) * expert(x[sel])
        return out
