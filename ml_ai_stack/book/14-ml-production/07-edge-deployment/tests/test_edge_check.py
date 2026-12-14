"""Tests for chapter 14.7's model-file checker and required-operator list."""
import copy

import numpy as np
import pytest

from edge_check import check_graph, required_ops
from edge_graph import deserialize, export_mlp, quantize_graph, serialize


@pytest.fixture(scope="module")
def models():
    rng = np.random.default_rng(0)
    layers = [(rng.normal(size=(8, 4)), rng.normal(size=8)), (rng.normal(size=(6, 8)), rng.normal(size=6)),
              (rng.normal(size=(3, 6)), rng.normal(size=3))]
    graph, inits = export_mlp(layers)
    qgraph, qinits = quantize_graph(graph, inits, rng.normal(size=(30, 4)))
    return graph, inits, qgraph, qinits


def test_valid_graphs_have_no_problems(models):
    graph, inits, qgraph, qinits = models
    assert check_graph(graph, inits) == [] and check_graph(qgraph, qinits) == []
    g2, i2 = deserialize(serialize(qgraph, qinits))            # still valid after a round trip
    assert check_graph(g2, i2) == []


def test_unknown_operator_and_arity(models):
    graph, inits, *_ = models
    g = copy.deepcopy(graph)
    g["nodes"][1]["op"] = "Swish"
    assert check_graph(g, inits) == ["node 1 (Swish -> a0): unknown operator 'Swish'"]
    g = copy.deepcopy(graph)
    g["nodes"][0]["inputs"] = ["x", "W0"]
    assert any("expects 3 inputs, has 2" in p for p in check_graph(g, inits))


def test_missing_initializer_reported_once(models):
    graph, inits, *_ = models
    i = {k: v for k, v in inits.items() if k != "W1"}
    problems = check_graph(graph, i)
    assert len(problems) == 1 and "'W1'" in problems[0]


def test_shape_mismatch_between_layers(models):
    graph, inits, *_ = models
    i = dict(inits)
    i["W1"] = np.zeros((6, 9), dtype=np.float32)               # layer 0 outputs 8 values, not 9
    problems = check_graph(graph, i)
    assert problems == ["node 2 (Gemm -> h1): weights 'W1' expect 9 inputs but 'a0' has 8"]
    i = dict(inits)
    i["b1"] = np.zeros(5, dtype=np.float32)
    assert any("bias 'b1'" in p for p in check_graph(graph, i))


def test_qgemm_dtype_scale_shape_and_nan(models):
    graph, inits, qgraph, qinits = models
    q = dict(qinits)
    q["W0_q"] = qinits["W0_q"].astype(np.float32)
    assert any("dtype float32, expected int8" in p for p in check_graph(qgraph, q))
    q = dict(qinits)
    q["W0_scale"] = qinits["W0_scale"][:3]
    assert any("scales 'W0_scale'" in p for p in check_graph(qgraph, q))
    i = dict(inits)
    w = inits["W0"].copy()
    w[0, 0] = np.inf
    i["W0"] = w
    assert check_graph(graph, i) == ["initializer 'W0' contains NaN or infinity"]


def test_missing_graph_output(models):
    graph, inits, *_ = models
    g = copy.deepcopy(graph)
    g["outputs"] = ["nowhere"]
    assert check_graph(g, inits) == ["graph output 'nowhere' is never produced"]


def test_required_ops_union(models):
    graph, _, qgraph, _ = models
    assert required_ops([graph]) == ["Gemm", "Relu"]
    assert required_ops([qgraph]) == ["QGemm", "Relu"]
    assert required_ops([graph, qgraph]) == ["Gemm", "QGemm", "Relu"]
    assert required_ops([]) == []
