import pytest
import torch
from torch import nn

from torch_buffers_devices import BufferDemo, pick_device, train_epoch_on
from torch_essentials import MLP, make_loaders


def test_buffer_not_a_parameter():
    m = BufferDemo()
    assert [n for n, _ in m.named_parameters()] == ["weight"]
    assert {n for n, _ in m.named_buffers()} == {"running_mean", "scratch"}


def test_persistent_buffer_in_state_dict_nonpersistent_not():
    keys = set(BufferDemo().state_dict())
    assert "running_mean" in keys and "scratch" not in keys and "plain" not in keys


def test_double_converts_buffers_not_plain_attribute():
    m = BufferDemo().double()
    assert m.running_mean.dtype == torch.float64 and m.scratch.dtype == torch.float64
    assert m.plain.dtype == torch.float32


def test_pick_device_cpu_when_nothing_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device().type == "cpu"


def test_pick_device_mps_when_only_mps_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device().type == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pick_device().type == "cuda"


def _epoch(dev):
    torch.manual_seed(0)
    loader, _ = make_loaders(batch_size=64, seed=0)
    net = MLP([64, 64, 10])
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    return train_epoch_on(net, loader, opt, nn.CrossEntropyLoss(), dev)


def test_loop_identical_with_or_without_explicit_cpu_move():
    assert _epoch("cpu") == _epoch(torch.device("cpu"))


def test_device_mismatch_raises_on_meta():
    net = MLP([4, 3]).to("meta")
    with pytest.raises(RuntimeError):
        net(torch.randn(2, 4))
