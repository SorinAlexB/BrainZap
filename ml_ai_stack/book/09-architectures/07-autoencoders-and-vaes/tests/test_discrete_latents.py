import numpy as np
import torch
from scipy.stats import chisquare

from autoencoders_vae import digits_data
from discrete_latents import (TinyVQVAE, VectorQuantizer, codebook_usage, gumbel_max, gumbel_softmax, join_quadrants,
                              split_quadrants, train_vqvae)


def test_gumbel_max_frequencies_match_softmax():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    logits = torch.log(torch.tensor(p, dtype=torch.float32))
    draws = gumbel_max(logits.expand(200_000, 4), torch.Generator().manual_seed(0)).numpy()
    counts = np.bincount(draws, minlength=4)
    assert chisquare(counts, p * 200_000).pvalue > 0.01
    # logits are shift invariant: adding a constant leaves the distribution unchanged
    draws2 = gumbel_max((logits + 5.0).expand(200_000, 4), torch.Generator().manual_seed(1)).numpy()
    assert chisquare(np.bincount(draws2, minlength=4), p * 200_000).pvalue > 0.01


def test_gumbel_softmax_temperature_and_hard_sample():
    logits = torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4])).expand(4000, 4)
    gen = torch.Generator().manual_seed(0)
    hot, warm = gumbel_softmax(logits, 0.1, gen=gen), gumbel_softmax(logits, 5.0, gen=gen)
    assert hot.max(1).values.mean() > warm.max(1).values.mean() + 0.4
    assert torch.allclose(hot.sum(1), torch.ones(4000), atol=1e-5)
    h = gumbel_softmax(logits, 1.0, hard=True, gen=gen)
    assert set(h.unique().tolist()) == {0.0, 1.0} and torch.equal(h.sum(1), torch.ones(4000))


def test_straight_through_gradient_equals_soft_gradient():
    w = torch.tensor([[1.0, 2.0, 3.0]])
    a = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    (gumbel_softmax(a, 0.7, hard=True, gen=torch.Generator().manual_seed(4)) * w).sum().backward()
    (gumbel_softmax(b, 0.7, hard=False, gen=torch.Generator().manual_seed(4)) * w).sum().backward()
    assert torch.allclose(a.grad, b.grad)


def test_quantization_picks_the_nearest_code_and_straight_through_is_identity():
    vq = VectorQuantizer(5, 3)
    vq.codebook.weight.data = torch.randn(5, 3)
    z = torch.randn(40, 3, requires_grad=True)
    q, loss, idx = vq(z)
    brute = ((z.detach()[:, None, :] - vq.codebook.weight[None]) ** 2).sum(-1).argmin(1)
    assert torch.equal(idx, brute)
    assert torch.allclose(q.detach(), vq.codebook.weight[idx])
    (q * torch.arange(3.0)).sum().backward()                                   # d/dz of a linear readout of q
    assert torch.allclose(z.grad, torch.arange(3.0).expand(40, 3))              # = the identity Jacobian
    d2 = ((z.detach() - vq.codebook.weight[idx]) ** 2).mean()
    assert torch.isclose(loss, 1.25 * d2)


def test_codebook_gradients_come_only_from_the_codebook_loss():
    vq = VectorQuantizer(4, 2)
    z = torch.randn(10, 2, requires_grad=True)
    _, loss, _ = vq(z)
    loss.backward()
    assert vq.codebook.weight.grad.abs().sum() > 0 and z.grad.abs().sum() > 0     # commitment moves the encoder output
    z2 = torch.randn(10, 2, requires_grad=True)
    q, _, _ = vq(z2)
    vq.zero_grad()
    q.sum().backward()
    assert vq.codebook.weight.grad is None or vq.codebook.weight.grad.abs().sum() == 0   # straight-through bypasses codes


def test_quadrant_split_roundtrip():
    x = torch.arange(64.0).view(1, 64)
    assert torch.equal(join_quadrants(split_quadrants(x)), x)
    assert split_quadrants(x)[0, 1].tolist() == [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31]


def test_vqvae_uses_its_codes_and_more_codes_reconstruct_better():
    Xtr, _, Xte, _ = digits_data()
    errs, usage = {}, {}
    for K in (4, 32):
        m = train_vqvae(Xtr, n_codes=K, epochs=60)
        with torch.no_grad():
            x = torch.as_tensor(Xte)
            errs[K] = torch.nn.functional.mse_loss(m(x)[0], x).item()
        usage[K] = codebook_usage(m, Xte)
    assert errs[32] < errs[4] and usage[32][0] >= 28 and usage[4][0] == 4
    idx = m(torch.as_tensor(Xte[:3]))[2]
    assert idx.shape == (3, 4) and torch.allclose(m.decode_tokens(idx), m(torch.as_tensor(Xte[:3]))[0], atol=1e-6)
