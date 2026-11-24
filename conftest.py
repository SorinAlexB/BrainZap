"""Root pytest config.

Each chapter keeps its code in `src/` and its exercise solutions in `solutions/`.
Tests live in `tests/`. This hook puts the chapter's `src/` and `solutions/`
folders on `sys.path` while that chapter's tests are collected, so a test can
simply write `from bigo import count_steps`.

Module names are unique across the whole book (enforced by tools/check_all.py),
so putting several chapters on the path never causes a clash.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def pytest_collect_file(file_path, parent):
    if file_path.suffix == ".py" and file_path.parent.name == "tests":
        chapter = file_path.parent.parent
        for sub in ("src", "solutions"):
            p = str(chapter / sub)
            if (chapter / sub).is_dir() and p not in sys.path:
                sys.path.insert(0, p)
    return None
