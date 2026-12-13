"""Reference solutions for the chapter 0.2 exercises.

Exercise 1 (order of steps), on macOS or Linux:

    git clone https://github.com/SorinAlexB/BrainZap.git   copy the repository
    cd BrainZap                                             move into it
    python3.13 -m venv .venv                                create the environment
    source .venv/bin/activate                               use it in this terminal
    python -m pip install -r requirements.txt               install pinned packages
    python tools/check_all.py book/00-start-here            run the checks

Only `source .venv/bin/activate` (and `cd BrainZap`) must be repeated in every
new terminal. On Windows the activation command is `.venv\\Scripts\\Activate.ps1`.
"""
from __future__ import annotations

import importlib.util
import re

# Distribution name in requirements.txt -> name you import.
BOOK_IMPORT_NAMES = {
    "numpy": "numpy", "pandas": "pandas", "scikit-learn": "sklearn",
    "matplotlib": "matplotlib", "pytest": "pytest", "PyYAML": "yaml",
    "nbformat": "nbformat", "nbclient": "nbclient", "ipykernel": "ipykernel",
    "scipy": "scipy", "sympy": "sympy", "statsmodels": "statsmodels",
    "torch": "torch", "duckdb": "duckdb", "networkx": "networkx", "pyarrow": "pyarrow",
    "jsonschema": "jsonschema",
}


def normalize_name(name: str) -> str:
    """PEP 503 normalization: lowercase, runs of '-', '_', '.' become '-'."""
    return re.sub(r"[-_.]+", "-", name).lower()


def version_tuple(version: str) -> tuple[int, ...]:
    """'2.15.0+cpu' -> (2, 15). Trailing zeros are removed so 3.13 == 3.13.0."""
    parts = [int(p) for p in version.split("+", 1)[0].strip().split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def is_at_least(version: str, minimum: str) -> bool:
    """True if `version` >= `minimum`, comparing numbers, not text."""
    return version_tuple(version) >= version_tuple(minimum)


def check_imports(names: dict[str, str]) -> dict[str, bool]:
    """Distribution name -> whether its import name can be found."""
    return {dist: importlib.util.find_spec(mod) is not None for dist, mod in names.items()}


def _compatible(v: tuple[int, ...], raw: str) -> bool:
    """~=raw: at least raw, and equal to raw on all but its last part."""
    parts = [int(p) for p in raw.split(".")]
    if len(parts) < 2:
        raise ValueError("~= needs at least two parts, like ~=1.4")
    prefix = tuple(parts[:-1])
    padded = v + (0,) * max(0, len(prefix) - len(v))
    return v >= version_tuple(raw) and padded[:len(prefix)] == prefix


def satisfies(version: str, spec: str) -> bool:
    """Does `version` meet every comma-separated clause of `spec`?"""
    v = version_tuple(version)
    for clause in spec.split(","):
        clause = clause.strip()
        m = re.fullmatch(r"(~=|==|!=|>=|<=|>|<)\s*([0-9]+(?:\.[0-9]+)*)", clause)
        if not m:
            raise ValueError(f"unsupported clause {clause!r}")
        op, raw = m.groups()
        w = version_tuple(raw)
        ok = {
            "==": v == w, "!=": v != w, ">=": v >= w,
            "<=": v <= w, ">": v > w, "<": v < w,
        }.get(op)
        if op == "~=":
            ok = _compatible(v, raw)
        if not ok:
            return False
    return True
