"""File sizes of block-wise quantized formats such as those stored in GGUF files (chapter 12.18).

GGUF is the single-file format of llama.cpp: tensors in one of many quantized layouts, plus a header with metadata
(architecture hyper-parameters, the tokenizer vocabulary and special tokens), so one file is enough to run a model.
Each layout stores weights in blocks, with one or two small numbers (scales) per block. Bits per weight therefore
exceed the nominal code width. The byte counts below follow the published block layouts.
"""
from __future__ import annotations

# name -> (weights per block, bytes per block, description)
BLOCK_FORMATS: dict[str, tuple[int, int, str]] = {
    "F16": (1, 2, "plain half precision"),
    "Q8_0": (32, 2 + 32, "32 codes of 8 bits and one fp16 scale"),
    "Q5_0": (32, 2 + 20, "32 codes of 5 bits and one fp16 scale"),
    "Q4_0": (32, 2 + 16, "32 codes of 4 bits and one fp16 scale"),
    "Q4_K": (256, 2 + 2 + 12 + 128, "256-weight superblock: fp16 scale and min, eight 6-bit scales and eight 6-bit mins, 4-bit codes"),
    "Q6_K": (256, 2 + 16 + 192, "256-weight superblock: fp16 scale, sixteen 8-bit scales, 6-bit codes"),
}


def bits_per_weight(fmt: str) -> float:
    """Bits per weight including the scales: 8 x bytes per block / weights per block."""
    n, nbytes, _ = BLOCK_FORMATS[fmt]
    return 8 * nbytes / n


def file_size_gb(params_billion: float, fmt: str, metadata_mb: float = 5.0) -> float:
    """Size in GB of a model whose weights all use `fmt`, plus a small header for the tokenizer and hyper-parameters.
    Real files mix formats (for example a "_M" variant keeps a few sensitive tensors at a higher precision), so this is
    a floor for the mixed variants."""
    return params_billion * bits_per_weight(fmt) / 8 + metadata_mb / 1000


def mixed_size_gb(params_billion: float, shares: dict[str, float], metadata_mb: float = 5.0) -> float:
    """Size when fractions of the weights use different formats; shares must sum to 1."""
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    return sum(params_billion * s * bits_per_weight(f) / 8 for f, s in shares.items()) + metadata_mb / 1000
