"""Generate notebook.ipynb for each chapter from its README.md.

The README is the single source of truth; the notebook is the same lesson with
runnable cells. Never edit a notebook by hand: edit the README and rerun this.

Usage:
  python tools/build_notebooks.py            write every notebook
  python tools/build_notebooks.py --check    fail if any notebook is stale
  python tools/build_notebooks.py --execute  also run every notebook top to bottom
  Any other argument is a path: only chapters under it are processed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat

sys.path.insert(0, str(Path(__file__).parent))
from bookutil import SINGLE_THREAD_ENV, chapters, split_cells  # noqa: E402

import os  # noqa: E402

os.environ.update(SINGLE_THREAD_ENV)  # inherited by notebook kernels

SETUP = (
    "# Setup cell (generated): makes this chapter's src/ importable.\n"
    "import sys, pathlib\n"
    "sys.path.insert(0, str(pathlib.Path('src').resolve()))"
)


def build(ch: Path) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cells = split_cells((ch / "README.md").read_text(encoding="utf-8"))
    nb.cells.append(nbformat.v4.new_code_cell(SETUP))
    for kind, text in cells:
        nb.cells.append(nbformat.v4.new_markdown_cell(text) if kind == "markdown"
                        else nbformat.v4.new_code_cell(text))
    for i, c in enumerate(nb.cells):  # stable ids so --check is deterministic
        c["id"] = f"cell-{i:03d}"
    return nb


def main(argv: list[str]) -> int:
    check, execute = "--check" in argv, "--execute" in argv
    stale, failed = [], []
    roots = [Path(a).resolve() for a in argv if not a.startswith("--")]
    selected = [ch for ch in chapters()
                if not roots or any(ch == r or r in ch.parents for r in roots)]
    for ch in selected:
        nb = build(ch)
        path = ch / "notebook.ipynb"
        text = nbformat.writes(nb) + "\n"
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(path)
        else:
            path.write_text(text, encoding="utf-8")
        if execute:
            from nbclient import NotebookClient
            try:
                NotebookClient(nb, timeout=900, kernel_name="python3",
                               resources={"metadata": {"path": str(ch)}}).execute()
            except Exception as e:  # noqa: BLE001
                failed.append((path, str(e)[-2000:]))
    for p in stale:
        print(f"stale notebook (run tools/build_notebooks.py): {p}")
    for p, e in failed:
        print(f"notebook failed: {p}\n{e}")
    print(f"build_notebooks: {len(selected)} chapters, {len(stale)} stale, {len(failed)} failed")
    return 1 if stale or failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
