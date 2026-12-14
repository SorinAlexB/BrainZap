"""Validate a model file before it ships, and list the operators a fleet needs (chapter 14.7, Step 11).

`check_graph` reads the graph format of `edge_graph.py` and returns human-readable problems. It
checks structure only: it never runs the model.
"""
from __future__ import annotations

import numpy as np

# operator -> number of inputs it takes
OPERATORS: dict[str, int] = {"Gemm": 3, "Relu": 1, "QGemm": 4}


def check_graph(graph: dict, inits: dict[str, np.ndarray]) -> list[str]:
    """List every problem found in (graph, initializers); an empty list means the file looks sound.

    Checks: unknown operators, wrong input counts, inputs that nothing defines, missing graph output,
    NaN or infinity in float weights, a QGemm whose weights are not int8, and mismatched widths
    between consecutive layers (also bias and scale lengths).
    """
    problems: list[str] = []
    for name, arr in sorted(inits.items()):
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            problems.append(f"initializer '{name}' contains NaN or infinity")
    defined = set(graph.get("inputs", [])) | set(inits)
    width: dict[str, int | None] = {n: None for n in graph.get("inputs", [])}
    for i, node in enumerate(graph.get("nodes", [])):
        op, where = node.get("op"), f"node {i} ({node.get('op')} -> {node.get('output')})"
        if op not in OPERATORS:
            problems.append(f"{where}: unknown operator '{op}'")
            defined.add(node.get("output"))
            width[node.get("output")] = None
            continue
        ins = node.get("inputs", [])
        if len(ins) != OPERATORS[op]:
            problems.append(f"{where}: expects {OPERATORS[op]} inputs, has {len(ins)}")
        for name in ins:
            if name not in defined:
                problems.append(f"{where}: input '{name}' is not a graph input, an initializer or an earlier output")
        out = node["output"]
        defined.add(out)
        if op == "Relu":
            width[out] = width.get(ins[0]) if ins else None
        else:                                              # Gemm and QGemm: x, weights, [scales,] bias
            w_name, b_name = ins[1] if len(ins) > 1 else None, ins[-1] if ins else None
            W, b = inits.get(w_name), inits.get(b_name)
            width[out] = None
            if W is None or W.ndim != 2:
                if W is not None:
                    problems.append(f"{where}: weights '{w_name}' must be 2-D, got shape {W.shape}")
                continue
            n_out, n_in = W.shape
            width[out] = n_out
            seen = width.get(ins[0])
            if seen is not None and seen != n_in:
                problems.append(f"{where}: weights '{w_name}' expect {n_in} inputs but '{ins[0]}' has {seen}")
            if b is not None and b.shape != (n_out,):
                problems.append(f"{where}: bias '{b_name}' has shape {b.shape}, expected ({n_out},)")
            if op == "QGemm":
                if W.dtype != np.int8:
                    problems.append(f"{where}: QGemm weights '{w_name}' have dtype {W.dtype}, expected int8")
                s = inits.get(ins[2]) if len(ins) > 2 else None
                if s is not None and s.shape != (n_out,):
                    problems.append(f"{where}: scales '{ins[2]}' have shape {s.shape}, expected ({n_out},)")
    for name in graph.get("outputs", []):
        if name not in defined:
            problems.append(f"graph output '{name}' is never produced")
    return problems


def required_ops(graphs: list[dict]) -> list[str]:
    """Sorted union of the operators used by a list of graphs: the operators a runtime must include."""
    return sorted({node["op"] for g in graphs for node in g["nodes"]})
