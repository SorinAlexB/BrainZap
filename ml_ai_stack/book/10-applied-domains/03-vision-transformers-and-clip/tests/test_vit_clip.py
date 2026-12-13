import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

from vit_clip import (TEST_TEMPLATE, PatchEmbedding, TinyCLIP, TinyViT, build_vocab, caption,
                      clip_loss, clip_loss_reference, encode_text, patchify, train_classifier,
                      train_clip, zero_shot_predict)
from vit_clip_solutions import (num_tokens, pixel_logreg_accuracy, recall_at_k, siglip_loss,
                                siglip_loss_reference, vit_cls_without_positions)

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def digits():
    d = load_digits()
    X = torch.tensor(d.images / 16.0, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(d.target)
    return train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)


def test_patchify_matches_unfold():
    x = torch.randn(3, 2, 8, 12)
    ref = F.unfold(x, kernel_size=4, stride=4).transpose(1, 2)    # (N, P, C*p*p)
    assert torch.allclose(patchify(x, 4), ref)
    with pytest.raises(ValueError):
        patchify(x, 5)


def test_patch_embedding_equals_strided_conv():
    torch.manual_seed(1)
    pe = PatchEmbedding(3, 4, 6)
    conv = nn.Conv2d(3, 6, 4, stride=4)
    with torch.no_grad():
        conv.weight.copy_(pe.proj.weight.reshape(6, 3, 4, 4))
        conv.bias.copy_(pe.proj.bias)
    x = torch.randn(2, 3, 12, 8)
    assert torch.allclose(pe(x), conv(x).flatten(2).transpose(1, 2), atol=1e-5)


def test_clip_loss_matches_reference_and_worked_example():
    g = torch.Generator().manual_seed(0)
    for n, s in [(2, 1.0), (5, 3.0), (16, 14.3)]:
        a, b = torch.randn(n, 7, generator=g), torch.randn(n, 7, generator=g)
        assert clip_loss(a, b, s).item() == pytest.approx(clip_loss_reference(a.numpy(), b.numpy(), s), rel=1e-5)
    u = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
    assert clip_loss(u, v, 1.0).item() == pytest.approx(0.44888, abs=1e-4)


def test_clip_loss_limits_and_invariances():
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(8, 4, generator=g), torch.randn(8, 4, generator=g)
    assert clip_loss(a, b, 1e-8).item() == pytest.approx(math.log(8), abs=1e-6)
    assert clip_loss(3 * a, 0.5 * b, 2.0).item() == pytest.approx(clip_loss(a, b, 2.0).item(), rel=1e-6)
    eye = torch.eye(8)
    assert clip_loss(eye, eye, 100.0).item() < 1e-6


def test_clip_loss_gradient_matches_finite_difference():
    g = torch.Generator().manual_seed(2)
    a = torch.randn(4, 3, generator=g, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, 3, generator=g, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda q: clip_loss(q, b, 5.0), (a,))


def test_vit_shapes_and_permutation_invariance_without_positions():
    torch.manual_seed(0)
    vit = TinyViT()
    x = torch.rand(3, 1, 8, 8)
    assert vit(x).shape == (3, 10)
    perm = torch.randperm(16)
    with torch.no_grad():
        f1 = vit_cls_without_positions(vit, x)
        f2 = vit_cls_without_positions(vit, x, perm)
    assert torch.allclose(f1, f2, atol=1e-5)
    assert num_tokens(224, 224, 16) == 197 and num_tokens(224, 224, 8) == 785


def test_vit_learns_digits(digits):
    Xtr, Xte, ytr, yte = digits
    torch.manual_seed(0)
    vit = TinyViT()
    hist = train_classifier(vit, Xtr, ytr, epochs=8)
    assert hist[-1] < hist[0] / 3
    with torch.no_grad():
        assert (vit(Xte).argmax(1) == yte).float().mean().item() > 0.8
    assert pixel_logreg_accuracy(Xtr.numpy(), ytr.numpy(), Xte.numpy(), yte.numpy()) > 0.9


def test_text_encoding():
    vocab = build_vocab()
    ids = encode_text([caption(3, TEST_TEMPLATE), "three"], vocab)
    assert ids.shape == (2, 6) and (ids[1, 1:] == 0).all()
    assert ids[0, 4] == vocab["three"]
    assert 0 not in vocab.values()


def test_tiny_clip_zero_shot_beats_chance(digits):
    Xtr, Xte, ytr, yte = digits
    vocab = build_vocab()
    torch.manual_seed(0)
    model = TinyCLIP(len(vocab))
    hist = train_clip(model, Xtr, ytr, vocab, epochs=12)
    assert hist[-1] < hist[0]
    acc = (zero_shot_predict(model, Xte, vocab) == yte).float().mean().item()
    assert acc > 0.4      # chance is 0.1; the README run reaches 0.907 after 20 epochs
    with torch.no_grad():
        sim = model.encode_image(Xte) @ model.encode_image(Xtr).T
    assert recall_at_k(sim, yte, ytr, k=5) > recall_at_k(sim, yte, ytr, k=1) - 1e-9


def test_recall_at_k_small():
    sim = torch.tensor([[0.9, 0.1, 0.5], [0.2, 0.3, 0.8]])
    assert recall_at_k(sim, torch.tensor([0, 1]), torch.tensor([0, 1, 2]), k=1) == 0.5
    assert recall_at_k(sim, torch.tensor([0, 1]), torch.tensor([0, 1, 2]), k=2) == 1.0


def test_siglip_matches_reference():
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(6, 5, generator=g), torch.randn(6, 5, generator=g)
    assert siglip_loss(a, b, 10.0, -10.0).item() == pytest.approx(
        siglip_loss_reference(a.numpy(), b.numpy(), 10.0, -10.0), rel=1e-5)
