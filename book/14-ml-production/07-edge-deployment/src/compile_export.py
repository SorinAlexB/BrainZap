"""Compile, export and inference-mode helpers for chapter 14.7."""
from __future__ import annotations

import logging
import statistics
import time

import torch
from torch import nn

logging.getLogger("torch._dynamo").setLevel(logging.ERROR)       # graph-break warnings are reported by explain()


class BreakyNet(nn.Module):
    """A layer followed by a Python `if` on a tensor value: .item() forces a graph break under torch.compile."""

    def __init__(self, d: int = 4):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        y = self.lin(x)
        if y.sum().item() > 0:
            y = y * 2
        return torch.relu(y)


class BranchlessNet(nn.Module):
    """The same function with the branch written as tensor arithmetic: one graph, no break."""

    def __init__(self, d: int = 4):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        y = self.lin(x)
        y = torch.where(y.sum() > 0, y * 2, y)
        return torch.relu(y)


def graph_report(model: nn.Module, x: torch.Tensor) -> tuple[int, int]:
    """(graphs, graph breaks) that torch.compile's tracer finds in one call of the model."""
    torch._dynamo.reset()
    ex = torch._dynamo.explain(model)(x)
    return ex.graph_count, ex.graph_break_count


def exported_ops(model: nn.Module, x: torch.Tensor, dynamic_batch: bool = False) -> tuple[list[str], torch.export.ExportedProgram]:
    """Aten operators of the torch.export graph, and the program itself."""
    shapes = {"input": {0: torch.export.Dim("batch", min=1, max=4096)}} if dynamic_batch else None
    ep = torch.export.export(model, (x,), dynamic_shapes=shapes)
    names = [str(n.target.__name__) if hasattr(n.target, "__name__") else str(n.target)
             for n in ep.graph.nodes if n.op == "call_function"]
    return [n.replace(".default", "") for n in names], ep


def median_ms(fn, repeats: int = 30, warmup: int = 3) -> float:
    """Median wall time of fn() in milliseconds after `warmup` untimed calls (the first compiled call is slow)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1e3)
    return statistics.median(times)
