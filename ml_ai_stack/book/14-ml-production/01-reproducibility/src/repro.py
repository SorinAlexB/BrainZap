"""Reproducibility helpers for chapter 14.1.

seed_everything      seed Python, NumPy and PyTorch in one call
fingerprint          a SHA-256 digest of model weights or arrays, for exact comparison
check_deterministic  run a function twice and report whether the results match bit for bit
capture_environment  record interpreter, OS, package versions and relevant settings
diff_environments    list the keys whose values differ between two captures
hash_split           assign a record to train or test from a hash of its ID
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import random
import sys
from typing import Any, Callable, Iterable

import numpy as np
import torch

ENV_VARS = ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")


def seed_everything(seed: int) -> np.random.Generator:
    """Seed `random`, NumPy's legacy global RNG and PyTorch (CPU and all GPUs).

    Returns a fresh `numpy.random.Generator` seeded with `seed`, which new code
    should use instead of the global NumPy state.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    return np.random.default_rng(seed)


def fingerprint(obj: Any) -> str:
    """SHA-256 hex digest of the exact bytes of a tensor, array, state_dict or module.

    Two fingerprints are equal only if every value, dtype and shape is equal.
    Keys of a state_dict are included, in sorted order. Every field is length-prefixed,
    so different structures cannot produce the same byte stream by concatenation.
    """
    h = hashlib.sha256()

    def put(b: bytes) -> None:
        """Length-prefix every field so adjacent fields cannot run together."""
        h.update(len(b).to_bytes(8, "big") + b)

    def feed(x: Any) -> None:
        if isinstance(x, torch.nn.Module):
            feed(x.state_dict())
        elif isinstance(x, dict):
            for k in sorted(x):
                put(str(k).encode())
                feed(x[k])
        elif isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            put(str(t.dtype).encode() + str(tuple(t.shape)).encode())
            put(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            put(str(a.dtype).encode() + str(a.shape).encode())
            put(a.tobytes())
        elif isinstance(x, (list, tuple)):
            put(str(len(x)).encode())
            for item in x:
                feed(item)
        else:
            put(repr(x).encode())

    feed(obj)
    return h.hexdigest()


def check_deterministic(fn: Callable[[], Any], runs: int = 2) -> bool:
    """Call `fn` `runs` times and return True if every result has the same fingerprint.

    `fn` must set its own seeds; this checks that doing so is enough.
    """
    if runs < 2:
        raise ValueError("need at least two runs to compare")
    prints = {fingerprint(fn()) for _ in range(runs)}
    return len(prints) == 1


def capture_environment(packages: Iterable[str] = ("numpy", "scipy", "scikit-learn", "torch"),
                        extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a JSON-serialisable record of where and with what a run happened."""
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    env = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "os": platform.system(),
        "machine": platform.machine(),
        "packages": versions,
        "env": {k: os.environ.get(k) for k in ENV_VARS},
        "torch_threads": torch.get_num_threads(),
        "torch_deterministic": torch.are_deterministic_algorithms_enabled(),
        "cuda_available": torch.cuda.is_available(),
    }
    if extra:
        env["extra"] = dict(extra)
    return env


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def diff_environments(a: dict[str, Any], b: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Map each dotted key whose value differs (or is missing on one side) to (a_value, b_value)."""
    fa, fb = _flatten(a), _flatten(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(fa.keys() | fb.keys()) if fa.get(k) != fb.get(k)}


def hash_split(key: str, test_fraction: float = 0.2, salt: str = "") -> str:
    """Return 'test' or 'train' from the SHA-256 of `salt + key`.

    The same key always lands in the same split, on any machine, in any run,
    no matter which other records exist.
    """
    if not 0.0 <= test_fraction <= 1.0:
        raise ValueError("test_fraction must be in [0, 1]")
    digest = hashlib.sha256((salt + key).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64  # uniform in [0, 1)
    return "test" if bucket < test_fraction else "train"
