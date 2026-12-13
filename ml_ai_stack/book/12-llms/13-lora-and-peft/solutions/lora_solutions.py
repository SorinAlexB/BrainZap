"""Reference solutions for the chapter 12.13 exercises.

Exercise 1 (by hand). Each 4096 x 4096 projection gets r * (4096 + 4096)
= 8 * 8192 = 65,536 LoRA parameters. Four projections in each of 32 layers:
32 * 4 * 65,536 = 8,388,608 (about 8.4 M). The same matrices hold
32 * 4 * 4096^2 = 2,147,483,648 weights, so LoRA trains 0.39% of them
(2r / d = 16 / 4096).

Exercise 2. Full fine-tuning of 7e9 parameters: 7e9 * 16 = 112 GB. LoRA with
2e7 trainable on a 16-bit base: (7e9 - 2e7) * 2 + 2e7 * 16 bytes = 14.3 GB.
On a 4-bit base: (7e9 - 2e7) * 0.5 + 2e7 * 16 bytes = 3.8 GB. Activations come
on top and grow with batch size and sequence length.

Exercise 4 (result on our machine). For the two qkv layers (192 x 64, so rank
at most 64) the full fine-tuning update keeps about 10% / 33% / 70-83% of its
energy at ranks 1 / 4 / 16, against 4% / 14% / 45% for a random Gaussian matrix.
The update is clearly more concentrated than noise, which is the LoRA
hypothesis, but in this tiny, briefly trained model it is not close to rank 1.
That matches Step 4: rank 1 recovers most, not all, of the full fine-tune.
"""
from __future__ import annotations

import torch


def lora_param_count(d_in: int, d_out: int, r: int) -> int:
    """Exercise 1. Trainable numbers in one LoRA adapter: A (r x d_in) and B (d_out x r)."""
    return r * (d_in + d_out)


def finetune_memory_gb(n_params: float, n_trainable: float, weight_bytes: float = 2.0,
                       bytes_per_trainable: float = 16.0) -> float:
    """Exercise 2. Weights + gradients + Adam state in GB (1e9 bytes), activations excluded.

    Full fine-tuning: every parameter is trainable and costs 16 bytes in
    mixed precision (2 fp16 weight + 2 fp16 grad + 4 fp32 master + 8 Adam).
    LoRA: frozen weights cost only their storage (2 bytes in 16-bit, 0.5 in
    4-bit as in QLoRA), trainable adapter weights cost the full 16 bytes.
    """
    frozen = n_params - n_trainable
    return (frozen * weight_bytes + n_trainable * bytes_per_trainable) / 1e9


def svd_to_lora(delta: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 3. Best rank-r factors (B, A) with B @ A closest to delta in Frobenius norm.

    Truncated SVD: delta = U S V^T, B = U_r sqrt(S_r), A = sqrt(S_r) V_r^T
    (Eckart-Young theorem).
    """
    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
    root = S[:r].sqrt()
    return U[:, :r] * root, root[:, None] * Vh[:r]


def energy_captured(delta: torch.Tensor, ranks: list[int]) -> list[float]:
    """Exercise 4. Fraction of ||delta||_F^2 kept by the best rank-r approximation, per r."""
    s2 = torch.linalg.svdvals(delta) ** 2
    return [float(s2[:r].sum() / s2.sum()) for r in ranks]
