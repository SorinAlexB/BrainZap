"""Reference solutions for the chapter 10.1 exercises.

Exercise 1 (parameter counts). A conv layer with c_in inputs, c_out outputs and
a k x k kernel has c_in*c_out*k^2 + c_out parameters. 3x3 conv, 64 -> 128:
64*128*9 + 128 = 73,856. Replacing ResNet-18's head (512 features) with a
10-class linear layer gives 512*10 + 10 = 5,130 trainable parameters for a
linear probe, against about 11.7 million in the whole network.

Exercise 2 (augmentation). On the 25-image target task, from-scratch training
with 100 epochs of Adam at lr 1e-3 (seed 1) reaches test accuracy 0.315 without
shifts and 0.371 with random shifts of up to 2 pixels. It helps, because the
shifts teach the model that the digit can sit anywhere, but it stays far below
the probe (0.635) and the fine-tuned model (0.668).

Exercise 3 (is the ranking real). For seeds 1, 2, 3 compare_strategies gives
scratch 0.315, 0.323, 0.294; probe 0.635, 0.637, 0.639; fine-tune 0.668, 0.668,
0.676. Yes, probe beats scratch for every seed. The spread between seeds within
a strategy is about 0.03 at most, the gap between probe and scratch is about 0.33,
ten times larger, so the ranking is not seed noise. (The seed changes the new
head and the from-scratch initialisation, not the 25 images, so this does not
measure variation from the choice of training images.)

Exercise 4 (gradual unfreezing). A new head is random, so at first its errors
are large and arbitrary, and the gradients it sends back into the backbone are
large and point in useless directions. Updating the backbone with them would
overwrite good features. Training the head first makes the head roughly correct,
so by the time the backbone is unfrozen its gradients are small and informative
and only nudge the features towards the new task.

Exercise 5 (BatchNorm and probing). In train() mode a BatchNorm layer
normalises with the statistics of the current batch and updates its running
mean and variance, even if its weights have requires_grad=False. During a
linear probe on a small, differently distributed target set, the running
statistics drift towards the target batches, so the "frozen" features change
from step to step, and at test time (eval mode) the features differ from those
the head was trained on. Fix: call backbone.eval() during probing (or set the
BatchNorm modules' momentum to 0).
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from transfer_cnn import SmallCNN, accuracy, freeze, train


def conv_params(c_in: int, c_out: int, k: int, bias: bool = True) -> int:
    """Parameters of a k x k Conv2d layer."""
    return c_in * c_out * k * k + (c_out if bias else 0)


def random_shift(x: torch.Tensor, max_shift: int, gen: torch.Generator) -> torch.Tensor:
    """Shift each image by an independent random offset in [-max_shift, max_shift] in each axis.

    Pixels that move out of the frame are dropped; pixels that move in are 0.
    """
    if max_shift == 0:
        return x.clone()
    n, _, h, w = x.shape
    padded = nn.functional.pad(x, (max_shift,) * 4)
    offs = torch.randint(0, 2 * max_shift + 1, (n, 2), generator=gen)
    out = torch.empty_like(x)
    for i in range(n):
        dy, dx = int(offs[i, 0]), int(offs[i, 1])
        out[i] = padded[i, :, dy:dy + h, dx:dx + w]
    return out


def train_augmented(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int,
                    lr: float, max_shift: int, seed: int = 0, batch_size: int = 32) -> list[float]:
    """Like transfer_cnn.train, but each batch is randomly shifted before the forward pass."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=gen)
        total = 0.0
        for start in range(0, len(x), batch_size):
            idx = perm[start:start + batch_size]
            loss = loss_fn(model(random_shift(x[idx], max_shift, gen)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(x))
    return history


def compare_strategies(pretrained: nn.Module, xt_train, yt_train, xt_test, yt_test,
                       seeds: list[int], epochs: int = 100) -> dict[str, list[float]]:
    """Test accuracy of scratch / probe / fine-tune for each seed (seed sets the new head and scratch init)."""
    res: dict[str, list[float]] = {"scratch": [], "probe": [], "finetune": []}
    for s in seeds:
        torch.manual_seed(s)
        scratch = SmallCNN(n_classes=5)
        train(scratch, xt_train, yt_train, epochs=epochs, lr=1e-3, seed=s)
        res["scratch"].append(accuracy(scratch, xt_test, yt_test))

        probe = copy.deepcopy(pretrained)
        torch.manual_seed(s)
        probe.head = nn.Linear(probe.head.in_features, 5)
        freeze(probe.features)
        train(probe, xt_train, yt_train, epochs=epochs, lr=1e-2, seed=s)
        res["probe"].append(accuracy(probe, xt_test, yt_test))

        ft = copy.deepcopy(pretrained)
        torch.manual_seed(s)
        ft.head = nn.Linear(ft.head.in_features, 5)
        train(ft, xt_train, yt_train, epochs=epochs, seed=s, param_groups=[
            {"params": ft.features.parameters(), "lr": 3e-4},
            {"params": ft.head.parameters(), "lr": 1e-2}])
        res["finetune"].append(accuracy(ft, xt_test, yt_test))
    return res


def gradual_unfreeze(pretrained: nn.Module, x, y, head_epochs: int, full_epochs: int,
                     head_lr: float = 1e-2, backbone_lr: float = 3e-4, seed: int = 0) -> nn.Module:
    """Phase 1: train only a new head. Phase 2: unfreeze the backbone and train all, backbone slower."""
    net = copy.deepcopy(pretrained)
    torch.manual_seed(seed)
    net.head = nn.Linear(net.head.in_features, 5)
    freeze(net.features)
    train(net, x, y, epochs=head_epochs, lr=head_lr, seed=seed)
    for p in net.features.parameters():
        p.requires_grad_(True)
    train(net, x, y, epochs=full_epochs, seed=seed + 1, param_groups=[
        {"params": net.features.parameters(), "lr": backbone_lr},
        {"params": net.head.parameters(), "lr": head_lr / 10}])
    return net
