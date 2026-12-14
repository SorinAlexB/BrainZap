import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from autoencoders_vae import digits_data
from ae_variants import (ConvAutoencoder, SparseAutoencoder, TiedAutoencoder, accuracy, bernoulli_kl, conv_out,
                         conv_transpose_out, dropout_noise, fit_reconstruction, gaussian_noise, greedy_stack,
                         labelled_subset, n_params, sparse_loss, train_classifier)


def test_tied_decoder_shares_the_encoder_matrix():
    m = TiedAutoencoder(10, 4, tied=True)
    assert not hasattr(m, "dec")
    assert [p.shape for p in m.parameters() if p.dim() == 2] == [torch.Size([4, 10])]     # one matrix only
    assert n_params(m) == 4 * 10 + 4 + 10                                                   # W, b_enc, b_dec
    h = torch.randn(3, 4)
    assert torch.allclose(m.decode(h), h @ m.enc.weight + m.dec_bias, atol=1e-6)
    # the single matrix receives gradient from BOTH the encoder and the decoder use
    x = torch.randn(5, 10)
    m(x).sum().backward()
    g_both = m.enc.weight.grad.clone()
    m.zero_grad()
    (m.enc(x)).relu().sum().backward()
    assert not torch.allclose(g_both, m.enc.weight.grad)
    untied = TiedAutoencoder(10, 4, tied=False)
    assert n_params(untied) - n_params(m) == 4 * 10 + 0 + 4 - 4 + 0 or n_params(untied) > n_params(m)


def test_denoising_beats_plain_on_noisy_inputs():
    Xtr, _, Xte, _ = digits_data()
    plain = fit_reconstruction(TiedAutoencoder(64, 32, tied=False), Xtr, epochs=40)
    dae = fit_reconstruction(TiedAutoencoder(64, 32, tied=False), Xtr, epochs=40, corrupt=gaussian_noise)
    xn = gaussian_noise(torch.as_tensor(Xte), torch.Generator().manual_seed(1))
    clean = torch.as_tensor(Xte)
    with torch.no_grad():
        assert F.mse_loss(dae(xn), clean) < F.mse_loss(plain(xn), clean)
        assert F.mse_loss(plain(clean), clean) < F.mse_loss(dae(clean), clean)           # the price on clean inputs


def test_noise_functions():
    x = torch.ones(10000)
    d = dropout_noise(x, torch.Generator().manual_seed(0), 0.3)
    assert abs(float((d == 0).float().mean()) - 0.3) < 0.02 and set(d.unique().tolist()) <= {0.0, 1.0}
    g = gaussian_noise(torch.zeros(100000), torch.Generator().manual_seed(0), 0.3)
    assert abs(float(g.std()) - 0.3) < 0.01


def test_conv_shape_formulas_match_torch():
    m = ConvAutoencoder()
    h = m.enc(torch.zeros(2, 1, 8, 8))
    assert h.shape == (2, 16, 2, 2) and m(torch.zeros(2, 1, 8, 8)).shape == (2, 1, 8, 8)
    assert conv_out(8, 3, 2, 1) == 4 and conv_out(4, 3, 2, 1) == 2
    assert conv_transpose_out(2, 3, 2, 1, 1) == 4 and conv_transpose_out(4, 3, 2, 1, 1) == 8
    for n, k, s, p in [(8, 3, 1, 1), (9, 5, 2, 2), (10, 2, 2, 0)]:
        assert nn.Conv2d(1, 1, k, s, p)(torch.zeros(1, 1, n, n)).shape[-1] == conv_out(n, k, s, p)
    for n, k, s, p, op in [(4, 3, 2, 1, 1), (5, 4, 2, 1, 0)]:
        assert nn.ConvTranspose2d(1, 1, k, s, p, op)(torch.zeros(1, 1, n, n)).shape[-1] == conv_transpose_out(n, k, s, p, op)


def test_bernoulli_kl_and_sparsity_penalty():
    rho = 0.05
    assert torch.allclose(bernoulli_kl(rho, torch.tensor([rho])), torch.zeros(1), atol=1e-6)
    p, q = 0.05, 0.4
    ref = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    assert np.isclose(bernoulli_kl(p, torch.tensor([q])).item(), ref, atol=1e-6)
    Xtr, *_ = digits_data()
    sp = SparseAutoencoder(64, 64)
    fit_reconstruction(sp, Xtr, epochs=30, forward=lambda m, xi, x: sparse_loss(m, xi, x, 0.05, 0.1))
    with torch.no_grad():
        assert float(sp.activations(torch.as_tensor(Xtr)).mean()) < 0.12


def test_greedy_stack_shapes_and_pretraining_is_within_noise_of_scratch():
    Xtr, ytr, Xte, yte = digits_data()
    sizes = (64, 128, 64, 32)
    stack = greedy_stack(Xtr, sizes=sizes, epochs=30, seed=0)
    assert [type(l).__name__ for l in stack] == ["Linear", "ReLU"] * 3
    assert stack(torch.as_tensor(Xte)).shape == (len(Xte), 32) and all(p.requires_grad for p in stack.parameters())
    pre, scratch = [], []
    for seed in range(3):
        idx = labelled_subset(ytr, 5, seed)
        st = greedy_stack(Xtr, sizes=sizes, epochs=60, seed=seed)
        pre.append(accuracy(train_classifier(st, Xtr[idx], ytr[idx], lr=3e-3, seed=seed), Xte, yte))
        torch.manual_seed(seed)
        sc = nn.Sequential(*[l for a, b in zip(sizes[:-1], sizes[1:]) for l in (nn.Linear(a, b), nn.ReLU())])
        scratch.append(accuracy(train_classifier(sc, Xtr[idx], ytr[idx], lr=3e-3, seed=seed), Xte, yte))
    assert min(np.mean(pre), np.mean(scratch)) > 0.65 and abs(np.mean(pre) - np.mean(scratch)) < 0.08    # no reliable gain


def test_labelled_subset_is_balanced():
    y = np.repeat(np.arange(10), 30)
    idx = labelled_subset(y, 5, seed=1)
    assert len(idx) == 50 and np.all(np.bincount(y[idx]) == 5) and len(set(idx)) == 50
