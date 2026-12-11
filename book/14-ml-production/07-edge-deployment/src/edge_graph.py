"""A tiny model-interchange format and runtime, to show what ONNX-style deployment means (chapter 14.7).

A model is a *graph* (a list of operator nodes naming their input and output tensors) plus
*initializers* (named weight arrays). The runtime needs no training framework: it only
implements each operator. ONNX is this idea with a standard operator set, a binary format and
optimised runtimes.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

from quantize_scratch import QParams, choose_qparams, int8_linear, quantize, quantize_per_channel


def export_mlp(layers: list[tuple[np.ndarray, np.ndarray]]) -> tuple[dict, dict[str, np.ndarray]]:
    """Float graph: Gemm (x W^T + b) nodes with Relu between them."""
    nodes, inits, cur = [], {}, "x"
    for i, (W, b) in enumerate(layers):
        inits[f"W{i}"], inits[f"b{i}"] = W.astype(np.float32), b.astype(np.float32)
        out = f"h{i}"
        nodes.append({"op": "Gemm", "inputs": [cur, f"W{i}", f"b{i}"], "output": out})
        cur = out
        if i < len(layers) - 1:
            nodes.append({"op": "Relu", "inputs": [cur], "output": f"a{i}"})
            cur = f"a{i}"
    return {"inputs": ["x"], "outputs": [cur], "nodes": nodes}, inits


def quantize_graph(graph: dict, inits: dict[str, np.ndarray], calib_inputs: np.ndarray,
                   bits: int = 8) -> tuple[dict, dict[str, np.ndarray]]:
    """Replace each Gemm by QGemm: int8 per-row weights, a uint8 input with calibrated min/max.

    Activation ranges come from running the float graph on `calib_inputs`.
    """
    env = {"x": calib_inputs.astype(np.float32)}
    new_nodes, new_inits = [], {}
    for node in graph["nodes"]:
        ins = [env[n] if n in env else inits[n] for n in node["inputs"]]
        if node["op"] == "Gemm":
            x, W, b = ins
            qx = choose_qparams(float(x.min()), float(x.max()), bits, symmetric=False)
            Wq, ws = quantize_per_channel(W.astype(np.float64), bits)
            name = node["inputs"][1]
            new_inits[name + "_q"] = Wq.astype(np.int8)
            new_inits[name + "_scale"] = ws.astype(np.float32)
            new_inits[node["inputs"][2]] = b
            new_nodes.append({"op": "QGemm", "inputs": [node["inputs"][0], name + "_q", name + "_scale",
                                                        node["inputs"][2]],
                              "output": node["output"],
                              "attrs": {"x_scale": qx.scale, "x_zero_point": qx.zero_point,
                                        "qmin": qx.qmin, "qmax": qx.qmax}})
            env[node["output"]] = x @ W.T + b
        else:
            new_nodes.append(dict(node))
            env[node["output"]] = np.maximum(ins[0], 0)
    return {**graph, "nodes": new_nodes}, new_inits


def run_graph(graph: dict, inits: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Execute the graph with numpy."""
    env: dict[str, np.ndarray] = {graph["inputs"][0]: np.asarray(x, dtype=np.float64)}
    get = lambda n: env[n] if n in env else inits[n].astype(np.float64) if inits[n].dtype != np.int8 else inits[n]
    for node in graph["nodes"]:
        ins = [get(n) for n in node["inputs"]]
        if node["op"] == "Gemm":
            xx, W, b = ins
            env[node["output"]] = xx @ W.T + b
        elif node["op"] == "Relu":
            env[node["output"]] = np.maximum(ins[0], 0)
        elif node["op"] == "QGemm":
            a = node["attrs"]
            qx = QParams(a["x_scale"], a["x_zero_point"], a["qmin"], a["qmax"])
            xq = quantize(ins[0], qx)
            env[node["output"]] = int8_linear(xq, qx, ins[1], ins[2], ins[3])
        else:
            raise ValueError(f"unsupported operator {node['op']}")
    return env[graph["outputs"][0]]


def serialize(graph: dict, inits: dict[str, np.ndarray]) -> bytes:
    """Graph as JSON plus weights as an uncompressed .npz, in one byte string."""
    buf = io.BytesIO()
    np.savez(buf, __graph__=np.frombuffer(json.dumps(graph).encode(), dtype=np.uint8), **inits)
    return buf.getvalue()


def deserialize(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    z = np.load(io.BytesIO(data))
    graph = json.loads(bytes(z["__graph__"]).decode())
    return graph, {k: z[k] for k in z.files if k != "__graph__"}


def save(path: str | Path, graph: dict, inits: dict[str, np.ndarray]) -> int:
    data = serialize(graph, inits)
    Path(path).write_bytes(data)
    return len(data)


def weight_bytes(inits: dict[str, np.ndarray]) -> int:
    return sum(v.nbytes for v in inits.values())
