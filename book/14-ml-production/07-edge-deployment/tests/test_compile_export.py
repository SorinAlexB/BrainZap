import pytest
import torch

from compile_export import BranchlessNet, BreakyNet, exported_ops, graph_report, median_ms


def _mlp():
    torch.manual_seed(0)
    return nn_seq().eval()


def nn_seq():
    return torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))


def test_inference_mode_outputs():
    m, x = _mlp(), torch.randn(5, 16)
    with torch.inference_mode():
        y = m(x)
    assert not y.requires_grad and y.is_inference()
    with torch.no_grad():
        z = m(x)
    assert not z.requires_grad and not z.is_inference()
    assert torch.equal(y, z)


def test_inference_tensor_cannot_enter_autograd():
    m, x = _mlp(), torch.randn(5, 16)
    with torch.inference_mode():
        y = m(x)
    lin = torch.nn.Linear(4, 2)
    with pytest.raises(RuntimeError, match="Inference tensors"):
        lin(y).sum().backward()
    ok = lin(y.clone()).sum()                                  # clone outside inference mode is an ordinary tensor
    ok.backward()


def test_compiled_equals_eager_aot():
    m, x = _mlp(), torch.randn(8, 16)
    c = torch.compile(m, backend="aot_eager")
    with torch.inference_mode():
        assert torch.allclose(c(x), m(x), atol=1e-6)


def test_compiled_equals_eager_inductor():
    m, x = _mlp(), torch.randn(8, 16)
    c = torch.compile(m)
    with torch.inference_mode():
        assert torch.allclose(c(x), m(x), atol=1e-5)


def test_graph_breaks():
    x = torch.randn(3, 4)
    assert graph_report(BranchlessNet(), x) == (1, 0)
    graphs, breaks = graph_report(BreakyNet(), x)
    assert breaks >= 1 and graphs >= 2


def test_branchless_equals_breaky():
    torch.manual_seed(0)
    a, b = BreakyNet(), BranchlessNet()
    b.load_state_dict(a.state_dict())
    for _ in range(4):
        x = torch.randn(3, 4) * 3
        assert torch.allclose(a(x), b(x))


def test_export_graph_and_run():
    m, x = _mlp(), torch.randn(8, 16)
    ops, ep = exported_ops(m, x)
    assert ops == ["linear", "relu", "linear"]
    assert torch.allclose(ep.module()(x), m(x), atol=1e-6)
    with pytest.raises(Exception):
        ep.module()(torch.randn(3, 16))                         # static batch size is baked in


def test_export_dynamic_batch():
    m = _mlp()
    _, ep = exported_ops(m, torch.randn(8, 16), dynamic_batch=True)
    x = torch.randn(3, 16)
    assert torch.allclose(ep.module()(x), m(x), atol=1e-6)


def test_median_ms_positive():
    assert median_ms(lambda: sum(range(1000)), repeats=5) > 0
