from functools import lru_cache

import numpy as np
import pytest
import torch

from edge_graph import (deserialize, export_mlp, quantize_graph, run_graph, save, serialize, weight_bytes)
from edge_model import (accuracy, forward_numpy, linear_weights, load_data, make_mlp, ste_fake_quant, train)
from quantize_scratch import fake_quant


@lru_cache(maxsize=1)
def trained():
    Xtr, Xte, ytr, yte = load_data()
    return train(make_mlp(), Xtr, ytr, epochs=20), Xtr, Xte, ytr, yte


def test_float_graph_matches_torch_and_numpy():
    m, Xtr, Xte, ytr, yte = trained()
    g, inits = export_mlp(linear_weights(m))
    with torch.no_grad():
        ref = m(torch.tensor(Xte, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(run_graph(g, inits, Xte), ref, atol=1e-4)
    np.testing.assert_allclose(forward_numpy(linear_weights(m), Xte), ref, atol=1e-4)


def test_quantized_graph_keeps_accuracy_and_is_smaller():
    m, Xtr, Xte, ytr, yte = trained()
    g, inits = export_mlp(linear_weights(m))
    gq, iq = quantize_graph(g, inits, Xtr)
    acc_f = (run_graph(g, inits, Xte).argmax(1) == yte).mean()
    acc_q = (run_graph(gq, iq, Xte).argmax(1) == yte).mean()
    assert acc_f - acc_q < 0.02
    assert weight_bytes(inits) / weight_bytes(iq) > 3.5
    assert len(serialize(g, inits)) > 3 * len(serialize(gq, iq))
    assert all(n["op"] in ("QGemm", "Relu") for n in gq["nodes"])
    assert iq["W0_q"].dtype == np.int8


def test_serialize_roundtrip_and_save(tmp_path):
    m, Xtr, Xte, ytr, yte = trained()
    g, inits = export_mlp(linear_weights(m))
    gq, iq = quantize_graph(g, inits, Xtr)
    g2, i2 = deserialize(serialize(gq, iq))
    assert np.array_equal(run_graph(g2, i2, Xte), run_graph(gq, iq, Xte))
    assert save(tmp_path / "m.npz", gq, iq) == (tmp_path / "m.npz").stat().st_size


def test_unsupported_op_raises():
    with pytest.raises(ValueError):
        run_graph({"inputs": ["x"], "outputs": ["y"], "nodes": [{"op": "Softmax", "inputs": ["x"], "output": "y"}]},
                  {}, np.zeros((1, 2)))


def test_quantization_bits_sweep_degrades_gracefully():
    m, Xtr, Xte, ytr, yte = trained()
    L = linear_weights(m)
    base = accuracy(L, Xte, yte)
    acc = {b: accuracy([(fake_quant(W, b, True), bb) for W, bb in L], Xte, yte) for b in (8, 4, 2)}
    assert base - acc[8] < 0.01
    assert acc[2] < acc[4] - 0.1


def test_qat_recovers_low_bit_accuracy():
    m, Xtr, Xte, ytr, yte = trained()
    m2 = make_mlp()
    m2.load_state_dict(m.state_dict())
    train(m2, Xtr, ytr, epochs=8, lr=1e-3, weight_transform=ste_fake_quant(2))
    L2 = linear_weights(m2)
    ptq = accuracy([(fake_quant(W, 2, True), bb) for W, bb in linear_weights(m)], Xte, yte)
    qat = accuracy([(fake_quant(W, 2, True), bb) for W, bb in L2], Xte, yte)
    assert qat > ptq + 0.1


def test_ste_forward_is_quantized_backward_is_identity():
    w = torch.randn(4, 8, requires_grad=True)
    out = ste_fake_quant(3)(w)
    assert len(torch.unique(out[0])) <= 7
    out.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))


def test_masked_training_keeps_zeros():
    _, Xtr, _, ytr, _ = trained()
    m = make_mlp()
    mask = torch.tensor(np.random.default_rng(0).random(m[0].weight.shape) > 0.8, dtype=torch.float32)
    train(m, Xtr, ytr, epochs=1, masks={0: mask})
    assert (m[0].weight.detach()[mask == 0] == 0).all()
