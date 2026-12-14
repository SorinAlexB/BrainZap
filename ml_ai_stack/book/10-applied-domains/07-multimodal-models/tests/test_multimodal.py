import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import multimodal_fusion as mm
from multimodal_solutions import (identity_at_init_and_gate_grad, info_nce_logit_grad, random_init_loss, recall_at_k,
                                  sigmoid_loss_bce)


# ------------------------------------------------------------ fusion

def test_xor_modalities_unimodal_useless_joint_learnable():
    i, t, y = mm.make_xor_modalities(2000, 0)
    i2, t2, y2 = mm.make_xor_modalities(1000, 1)
    assert abs(y.mean() - 0.5) < 0.05
    for a, a2 in ((i, i2), (t, t2), (np.hstack([i, t]), np.hstack([i2, t2]))):
        assert abs(LogisticRegression(max_iter=2000).fit(a, y).score(a2, y2) - 0.5) < 0.07
    outer = lambda p, q: np.einsum("ni,nj->nij", p, q).reshape(len(p), -1)
    assert LogisticRegression(max_iter=2000).fit(outer(i, t), y).score(outer(i2, t2), y2) > 0.95
    assert MLPClassifier((32,), max_iter=1000, random_state=0).fit(np.hstack([i, t]), y).score(np.hstack([i2, t2]), y2) > 0.95


# ------------------------------------------------------------ losses

def _rand(n, d, seed):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("n,scale", [(2, 1.0), (5, 10.0), (16, 30.0)])
def test_info_nce_matches_reference_and_torch(n, scale):
    a, b = _rand(n, 7, 0), _rand(n, 7, 1)
    mine = mm.info_nce(a, b, scale).item()
    assert mine == pytest.approx(mm.info_nce_reference(a.numpy(), b.numpy(), scale), abs=1e-5)
    logits = scale * F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    t = torch.arange(n)
    assert mine == pytest.approx(((F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t)) / 2).item(), abs=1e-5)


def test_info_nce_scale_zero_is_log_n():
    for n in (2, 8, 64):
        assert mm.info_nce(_rand(n, 5, 0), _rand(n, 5, 1), 0.0).item() == pytest.approx(random_init_loss(n), abs=1e-6)


def test_info_nce_perfect_alignment_has_low_loss_and_symmetry():
    a = _rand(8, 16, 0)
    assert mm.info_nce(a, a, 50.0).item() < 1e-6
    b = _rand(8, 16, 1)
    assert mm.info_nce(a, b, 5.0).item() == pytest.approx(mm.info_nce(b, a, 5.0).item(), abs=1e-6)


def test_info_nce_invariant_to_embedding_scale_and_stable_for_big_logits():
    a, b = _rand(6, 4, 0), _rand(6, 4, 1)
    assert mm.info_nce(3.0 * a, 0.2 * b, 10.0).item() == pytest.approx(mm.info_nce(a, b, 10.0).item(), abs=1e-5)
    assert torch.isfinite(mm.info_nce(a, b, 1e4))


def test_logit_gradient_formula():
    s = _rand(6, 6, 3).requires_grad_(True)
    n = len(s)
    loss = (torch.logsumexp(s, dim=1) - s.diagonal()).mean()
    loss.backward()
    assert torch.allclose(s.grad, info_nce_logit_grad(s.detach()), atol=1e-6)
    assert torch.allclose(info_nce_logit_grad(s.detach()).sum(1), torch.zeros(n), atol=1e-6)


def test_sigmoid_loss_matches_bce_formulation():
    a, b = _rand(7, 5, 0), _rand(7, 5, 1)
    assert mm.sigmoid_loss(a, b, 10.0, -5.0).item() == pytest.approx(sigmoid_loss_bce(a, b, 10.0, -5.0).item(), abs=1e-5)
    # one pair, perfectly aligned, large t: tiny loss
    assert mm.sigmoid_loss(a[:1], a[:1], 10.0, 0.0).item() < 1e-3


def test_sigmoid_loss_pair_terms_are_independent_of_batch():
    a, b = _rand(4, 5, 0), _rand(4, 5, 1)
    cos = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    want = sum(-F.logsigmoid((1 if i == j else -1) * (3.0 * cos[i, j] + 0.5)) for i in range(4) for j in range(4)) / 4
    assert mm.sigmoid_loss(a, b, 3.0, 0.5).item() == pytest.approx(want.item(), abs=1e-5)


def test_recall_at_k():
    sim = torch.tensor([[0.9, 0.1, 0.0], [0.8, 0.5, 0.1], [0.1, 0.2, 0.3]])
    assert recall_at_k(sim, 1) == pytest.approx(2 / 3) and recall_at_k(sim, 2) == pytest.approx(1.0)
    assert mm.recall_at_1(torch.eye(4), torch.eye(4)) == (1.0, 1.0)


# ------------------------------------------------------------ contrastive training

def test_paired_data_share_the_latent():
    img, txt, z = mm.make_paired(10, 0)
    img2, txt2, z2 = mm.make_paired(10, 0, z=z)
    assert torch.equal(img, img2) and torch.equal(txt, txt2) and z.shape == (10, 8)
    assert img.shape == (10, 32) and txt.shape == (10, 24)


def test_two_tower_learns_retrieval_and_zero_shot():
    torch.manual_seed(0)
    img, txt, _ = mm.make_paired(2000, 0)
    ti, tt, _ = mm.make_paired(300, 1)
    model = mm.TwoTower()
    losses = mm.train_two_tower(model, img, txt, steps=300, batch=64)
    assert losses[-1] < 0.1 * losses[0]
    with torch.no_grad():
        i2t, t2i = mm.recall_at_1(model.image(ti[:100]), model.text(tt[:100]))
        rng = np.random.default_rng(5)
        centres = 1.5 * rng.standard_normal((10, 8))
        lab = np.repeat(np.arange(10), 30)
        ci, _, _ = mm.make_paired(300, 2, z=np.repeat(centres, 30, 0) + 0.3 * rng.standard_normal((300, 8)))
        _, ct, _ = mm.make_paired(10, 3, z=centres, noise=0.0)
        sim = F.normalize(model.image(ci), dim=-1) @ F.normalize(model.text(ct), dim=-1).T
    assert i2t > 0.9 and t2i > 0.85
    assert (sim.argmax(1).numpy() == lab).mean() > 0.9      # chance is 0.1


def test_more_negatives_help():
    img, txt, _ = mm.make_paired(2000, 0)
    ti, tt, _ = mm.make_paired(100, 1)
    acc = {}
    for n in (4, 64):
        torch.manual_seed(0)
        model = mm.TwoTower()
        mm.train_two_tower(model, img, txt, steps=300, batch=n)
        with torch.no_grad():
            acc[n] = mm.recall_at_1(model.image(ti), model.text(tt))[0]
    assert acc[64] > acc[4] + 0.2


# ------------------------------------------------------------ VLM blocks

def test_gated_cross_attention_identity_at_init_and_gate_gradient():
    torch.manual_seed(0)
    layer = mm.GatedCrossAttention(16, 4)
    x, img = torch.randn(3, 5, 16), torch.randn(3, 7, 16)
    diff, gate_grad = identity_at_init_and_gate_grad(layer, x, img)
    assert diff == 0.0 and gate_grad > 0
    assert layer.attn.in_proj_weight.grad.abs().max().item() == 0.0   # attention weights get no gradient yet
    with torch.no_grad():
        layer.gate.fill_(1.0)
    assert identity_at_init_and_gate_grad(layer, x, img)[0] > 1e-3


def test_resampler_output_size_is_fixed():
    torch.manual_seed(0)
    r = mm.QueryResampler(16, n_queries=4)
    assert r(torch.randn(2, 9, 16)).shape == (2, 4, 16) and r(torch.randn(2, 100, 16)).shape == (2, 4, 16)


def test_projector_shape():
    assert mm.Projector(8, 32)(torch.randn(3, 4, 8)).shape == (3, 4, 32)


def test_patch_task_labels():
    patches, question, answer = mm.make_patch_task(50, 0, noise=0.0)
    protos = torch.tensor(np.random.default_rng(7).standard_normal((6, 8)), dtype=torch.float32)
    for k in range(50):
        assert torch.allclose(patches[k, question[k]], protos[answer[k]])


@pytest.mark.parametrize("cls,kw,low,high", [
    (mm.PrefixVLM, {}, 0.97, 1.01),
    (mm.CrossAttentionVLM, {}, 0.97, 1.01),
])
def test_vlms_solve_the_patch_task(cls, kw, low, high):
    torch.manual_seed(0)
    model = cls(**kw)
    mm.train_patch_model(model, steps=500)
    assert low <= mm.patch_accuracy(model, 1000) <= high


def test_models_that_lose_the_layout_cannot_solve_it():
    torch.manual_seed(0)
    pooled, bag = mm.PooledBaseline(), mm.PrefixVLM(use_position=False)
    for m in (pooled, bag):
        mm.train_patch_model(m, steps=500)
        # ceiling: E[max colour count]/4 = 0.456 for 4 patches of 6 colours, so guessing among
        # the colours present cannot beat about 0.456; allow 0.05 of sampling noise
        assert 0.3 < mm.patch_accuracy(m, 1000) <= 0.456 + 0.05
