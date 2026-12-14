"""Reference solutions for the chapter 16.4 exercises.

Exercise 2 (written). At 'resid_pre.0' the vector at a value position is the
value token's embedding plus a position embedding. Nothing in it depends on the
key that precedes the value, so no probe can decode that key: accuracy stays at
chance (1/8). After layer 0, a head has copied the key into the value position,
and a linear probe decodes it. This shows where the information first becomes
available. It does not show that later layers use it; for that you intervene
(patch or ablate) and watch the output.

Exercise 1 (answer). With the chapter's model the two layer-1 heads supply
nearly all of the logit difference (about 7.5 and 6.2 out of roughly 13.6); the
embedding and the layer-0 heads are below 1% each.

Exercise 3 (written part). Zero ablation sets a head's output to a vector the
model never produced, so downstream components may break for reasons unrelated
to what the head normally computes, and it overstates the head's importance.
Mean ablation keeps the output at its typical value, removing only the part that
varies with the input.

Exercise 4 (answer). In the chapter's model the two noising shares are about
0.54 and 0.46 and sum to 1. The late heads write straight into the logits, which
are additive, so their effects on the logit difference add. Accuracy is not
additive: it is a threshold on the sign of the logit difference, so losing half
of a large margin leaves the argmax unchanged.

Exercise 5 (answer). In a run with the chapter's toy model, top-k SAEs with
k = 1 and k = 2 recovered about half of the 20 true features at cosine > 0.95,
fewer than the tuned L1 SAE (20 of 20). An L1 penalty shrinks the activations
it keeps, so the reconstruction is biased low; top-k has no such shrinkage. But
top-k forces exactly k latents on for every example, while here an example has
zero, one or several active features, so it must either merge features or fill
unused slots with noise.

Exercise 6 (answer). In a run with the chapter's settings the toy model's own
error was about 0.0021. Splicing in the lambda = 0.03 SAE gave about 0.0023
(nearly faithful, but its latents are mixtures of features), while the lambda = 0.3
SAE, which recovers every true direction, gave about 0.0057, roughly 2.7 times
worse, because the penalty shrinks its reconstruction. Low reconstruction error,
faithful downstream behaviour and recovery of the true features are three
different properties and an SAE can have any subset of them.
"""
from __future__ import annotations

import numpy as np
import torch

from mechinterp import TinyTransformer, logit_diff
from superposition import SparseAutoencoder, ToySuperposition, sparse_features


def component_shares(dla: dict[str, float]) -> dict[str, float]:
    """Each component's direct logit attribution divided by the total."""
    total = sum(dla.values())
    return {k: v / total for k, v in dla.items()}


@torch.no_grad()
def mean_ablate_accuracy(model: TinyTransformer, tokens: torch.Tensor, answers: torch.Tensor,
                         layer: int, head: int) -> float:
    """Accuracy when head (layer, head)'s output is replaced, at every position,
    by its mean over the batch at that position."""
    cache: dict = {}
    model(tokens, cache=cache)
    mean = cache[f"head_out.{layer}"][:, :, head].mean(dim=0, keepdim=True)   # (1, T, d_model)

    def replace(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[:, :, head] = mean
        return x

    logits = model(tokens, patches={f"head_out.{layer}": replace})
    return float((logits[:, -1].argmax(-1) == answers).float().mean())


@torch.no_grad()
def patch_head_noising(model: TinyTransformer, clean: torch.Tensor, corrupt: torch.Tensor,
                       layer: int, head: int, position: int | None,
                       clean_ans: torch.Tensor, corrupt_ans: torch.Tensor) -> float:
    """Noising patch: run `clean`, but put the head's output from the corrupted run
    at `position`. Returns the fraction of the clean logit difference that is lost
    (1 = the corrupted value destroys the behaviour, 0 = no effect)."""
    corrupt_cache: dict = {}
    corrupt_logits = model(corrupt, cache=corrupt_cache)
    clean_logits = model(clean)
    name = f"head_out.{layer}"
    saved = corrupt_cache[name]

    def replace(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        sl = slice(None) if position is None else position
        x[:, sl, head] = saved[:, sl, head]
        return x

    patched = model(clean, patches={name: replace})
    ld_clean = logit_diff(clean_logits, clean_ans, corrupt_ans)
    ld_corrupt = logit_diff(corrupt_logits, clean_ans, corrupt_ans)
    ld_patched = logit_diff(patched, clean_ans, corrupt_ans)
    return float(((ld_clean - ld_patched) / (ld_clean - ld_corrupt)).mean())


def train_topk_sae(acts: torch.Tensor, d_dict: int, k: int, steps: int = 4000,
                   batch: int = 512, lr: float = 3e-3, seed: int = 0) -> SparseAutoencoder:
    """Sparse autoencoder with a top-k activation instead of an L1 penalty: after
    the ReLU, keep only the k largest latents of each example. Trained on MSE only."""
    torch.manual_seed(seed)
    sae = SparseAutoencoder(acts.shape[1], d_dict, seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        x = acts[torch.randint(0, len(acts), (batch,))]
        f = sae.encode(x)
        top = f.topk(k, dim=1)
        f = torch.zeros_like(f).scatter(1, top.indices, top.values)
        loss = ((x - (f @ sae.W_dec.T + sae.b_dec)) ** 2).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()
    return sae


@torch.no_grad()
def sae_splice_loss(toy: ToySuperposition, sae: SparseAutoencoder, sparsity: float,
                    n_samples: int = 20000, seed: int = 99) -> tuple[float, float]:
    """Mean squared error of the toy model's output when its hidden vector is
    replaced by the SAE's reconstruction, and the error of the toy model itself.
    Returns (spliced, original)."""
    x = sparse_features(np.random.default_rng(seed), n_samples, toy.W.shape[1], sparsity)
    h = toy.hidden(x)
    h_hat, _ = sae(h)
    spliced = torch.relu(h_hat @ toy.W + toy.b)
    original = toy(x)
    return float(((spliced - x) ** 2).mean()), float(((original - x) ** 2).mean())
