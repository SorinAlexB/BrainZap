"""Resolve a console-script entry point string such as 'mltool.cli:main', as an installer does."""
from __future__ import annotations

import importlib
import tomllib
from collections.abc import Callable
from pathlib import Path


def load_entry_point(spec: str) -> Callable:
    """'package.module:function' -> the function. Raises ValueError for a malformed spec."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"entry point must look like 'package.module:function', got {spec!r}")
    obj = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def console_scripts(pyproject_path: str | Path) -> dict[str, str]:
    """The [project.scripts] table of a pyproject.toml: command name -> entry point string."""
    data = tomllib.loads(Path(pyproject_path).read_text())
    return dict(data.get("project", {}).get("scripts", {}))
