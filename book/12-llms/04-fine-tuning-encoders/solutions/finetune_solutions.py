"""Solutions for chapter 12.4 exercises.

Measured with the README's pretrained encoder, 16 labelled sentences, 5 seeds, unseen-synonym accuracy (numbers from one run of the README setup; they may vary slightly with seeds and library versions):

- Exercise 3: uniform encoder rate 3e-2 gives 0.68 (README step 6); discriminative rates with
  base 3e-2 and decay 0.5 give 0.87. Slowing the lower layers recovers most of what the large rate destroyed.
- Exercise 4: linear probes on the embeddings, block 1 and block 2 give 0.97, 0.98, 1.00. Even the
  pooled embedding layer separates the topics, because pretraining already clustered the word
  vectors; the last layer is best, by a little. On this task there is little left for fine-tuning to add.
- Exercise 5: gradual unfreezing at encoder rate 1e-2 reaches 0.87, below uniform full fine-tuning at the
  same rate (0.93). Gradual unfreezing is not automatically better: here the lower layers get fewer epochs
  at the same large rate, and the benefit Howard and Ruder report is for deeper models and harder tasks.
"""
from __future__ import annotations

import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from encoder_finetune import SequenceClassifier, mean_pool, set_trainable


def block_params(d: int) -> int:
    """Parameters of one pre-norm encoder block: attention 4d^2+4d, feed-forward 8d^2+5d, two LayerNorms 4d."""
    return 12 * d * d + 13 * d


def trainable_by_mode(d: int, n_layers: int, n_classes: int, vocab_size: int, max_len: int, mode: str) -> int:
    """Exercise 1. Trainable parameters of a SequenceClassifier in each freezing mode."""
    head = n_classes * d + n_classes
    if mode == "head":
        return head
    if mode in ("top1", "top2"):
        k = 1 if mode == "top1" else 2
        return head + 2 * d + k * block_params(d)
    if mode == "all":
        return (vocab_size + max_len) * d + n_layers * block_params(d) + 2 * d + head
    raise ValueError(mode)


def why_chance() -> str:
    """Exercise 2 (written answer).

    The embedding row of a token only receives gradient when that token appears in a training
    sentence. A side-b word never appears, so its row is still the random initialisation
    (std 0.02), and the encoder sees an unknown-looking vector at that position. The other
    words in the sentence (function words such as `the`) carry no topic information, so the
    classifier is left guessing, about 1 in 4 on four balanced topics. If the training set held
    one sentence per synonym, every word would receive gradient and the from-scratch model would
    do far better on side b, but it would then need labelled data for every word, which is
    exactly what pretraining lets us avoid.
    """
    return "see docstring"


def llrd_groups(model: SequenceClassifier, base_lr: float, decay: float, lr_head: float) -> list[dict]:
    """Exercise 3. Top block gets base_lr, each lower block decay times the one above,
    embeddings (and position embeddings) the lowest rate; the final LayerNorm shares the top rate."""
    blocks = list(model.encoder.blocks)
    L = len(blocks)
    groups = [{"params": list(model.head.parameters()), "lr": lr_head}]
    groups.append({"params": list(model.encoder.ln.parameters()), "lr": base_lr})
    for i, blk in enumerate(blocks):
        groups.append({"params": list(blk.parameters()), "lr": base_lr * decay ** (L - 1 - i)})
    emb = list(model.encoder.tok.parameters()) + list(model.encoder.pos.parameters())
    groups.append({"params": emb, "lr": base_lr * decay ** L})
    return groups


def fit_llrd(model: SequenceClassifier, ids, y, groups, epochs: int = 20, batch: int = 16, seed: int = 0):
    """Train with the given parameter groups (full fine-tuning)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ids), generator=g)
        for i in range(0, len(ids), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.cross_entropy(model(ids[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def layer_features(encoder, ids: torch.Tensor) -> list[torch.Tensor]:
    """Exercise 4. Mean-pooled hidden state after the embeddings and after each block
    (the final LayerNorm is not applied)."""
    encoder.eval()
    pad_mask = ids == encoder.pad_id
    x = encoder.tok(ids) + encoder.pos(torch.arange(ids.shape[1]))
    out = [mean_pool(x, ids, encoder.pad_id)]
    for blk in encoder.blocks:
        x = blk(x, pad_mask)
        out.append(mean_pool(x, ids, encoder.pad_id))
    return out


def hidden_after_blocks(encoder, ids: torch.Tensor) -> torch.Tensor:
    """Last block output (before the final LayerNorm), per token."""
    encoder.eval()
    pad_mask = ids == encoder.pad_id
    x = encoder.tok(ids) + encoder.pos(torch.arange(ids.shape[1]))
    for blk in encoder.blocks:
        x = blk(x, pad_mask)
    return x


def probe_accuracies(encoder, train_x, train_y, test_x, test_y) -> list[float]:
    """Logistic-regression accuracy on the test set for each layer's pooled features."""
    ftr, fte = layer_features(encoder, train_x), layer_features(encoder, test_x)
    accs = []
    for a, b in zip(ftr, fte):
        clf = LogisticRegression(C=100.0, max_iter=2000).fit(a.numpy(), train_y.numpy())
        accs.append(float((clf.predict(b.numpy()) == test_y.numpy()).mean()))
    return accs


def fit_gradual(model: SequenceClassifier, ids, y, epochs: int, lr_head: float = 1e-2,
                lr_encoder: float = 1e-2, batch: int = 16, seed: int = 0) -> list[int]:
    """Exercise 5. Epoch 0 trains the head only; epoch e from 1 to L adds the top e blocks (and, from
    epoch 1, the final LayerNorm); epoch L + 1 and later also train the embeddings.
    Returns the number of trainable parameters used in each epoch."""
    g = torch.Generator().manual_seed(seed)
    L = len(model.encoder.blocks)
    counts = []
    for e in range(epochs):
        set_trainable(model, "head")
        k = min(e, L)
        for blk in list(model.encoder.blocks)[L - k:]:
            for p in blk.parameters():
                p.requires_grad = True
        if k >= 1:
            for p in model.encoder.ln.parameters():
                p.requires_grad = True
        if e >= L + 1:
            for p in model.encoder.parameters():
                p.requires_grad = True
        # a new optimizer each epoch, built from the currently trainable parameters
        enc = [p for p in model.encoder.parameters() if p.requires_grad]
        groups = [{"params": list(model.head.parameters()), "lr": lr_head}]
        if enc:
            groups.append({"params": enc, "lr": lr_encoder})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        counts.append(sum(p.numel() for p in model.parameters() if p.requires_grad))
        model.train()
        perm = torch.randperm(len(ids), generator=g)
        for i in range(0, len(ids), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.cross_entropy(model(ids[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return counts


def lora_gpt_classifier(pretrained, cfg, pad_id: int, r: int = 4, alpha: float = 8.0,
                        targets: tuple[str, ...] = ("W_q", "W_v"), seed: int = 0):
    """Exercise 6. A GPT classifier whose trunk is frozen and adapted with LoRA (chapter 12.13) on the
    attention maps named in `targets`; the new classification head stays fully trainable.

    Measured on the README setup (16 labelled sentences, 5 seeds): see the exercise text in exercises.md
    for how to compare its trainable-parameter count and unseen-synonym accuracy with the `last` mode."""
    import sys
    from pathlib import Path
    lora_src = str(Path(__file__).resolve().parents[2] / "13-lora-and-peft" / "src")
    if lora_src not in sys.path:
        sys.path.append(lora_src)
    from gpt_classifier import gpt_classifier
    from lora import apply_lora
    clf = gpt_classifier(pretrained, cfg, 4, pad_id, "last", seed=seed)
    apply_lora(clf.gpt, r=r, alpha=alpha, targets=targets)      # freezes the trunk, wraps the target layers
    for p in clf.head.parameters():
        p.requires_grad = True
    return clf
