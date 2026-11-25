"""Shared helpers for the book's tooling. Standard library plus PyYAML only."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Checks run many chapters at once, often on shared CI machines where
# multi-threaded BLAS/OpenMP oversubscribes the CPU and becomes far slower.
# One thread per process keeps every check fast and deterministic.
SINGLE_THREAD_ENV = {k: "1" for k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
BOOK = ROOT / "book"

FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```\s*$", re.S | re.M)


@dataclass
class Block:
    lang: str
    code: str
    line: int  # 1-based line of the opening fence

    @property
    def runnable(self) -> bool:
        first = self.code.lstrip().splitlines()[0] if self.code.strip() else ""
        return self.lang == "python" and not first.startswith("# no-run")


def chapters() -> list[Path]:
    """Every chapter folder: book/NN-part/NN-chapter/ containing README.md."""
    out = []
    for part in sorted(BOOK.glob("[0-9][0-9]-*")):
        for ch in sorted(part.glob("[0-9][0-9]-*")):
            if (ch / "README.md").exists():
                out.append(ch)
    return out


def blocks(md_text: str) -> list[Block]:
    out = []
    for m in FENCE.finditer(md_text):
        line = md_text.count("\n", 0, m.start()) + 1
        out.append(Block(m.group(1).lower(), m.group(2), line))
    return out


def split_cells(md_text: str) -> list[tuple[str, str]]:
    """Split a README into ('markdown' | 'code', text) cells for a notebook.

    Runnable python blocks become code cells; everything else stays markdown.
    """
    cells: list[tuple[str, str]] = []
    pos = 0
    for m in FENCE.finditer(md_text):
        b = Block(m.group(1).lower(), m.group(2), 0)
        if not b.runnable:
            continue
        before = md_text[pos:m.start()].strip("\n")
        if before.strip():
            cells.append(("markdown", before))
        cells.append(("code", b.code.rstrip("\n")))
        pos = m.end()
    rest = md_text[pos:].strip("\n")
    if rest.strip():
        cells.append(("markdown", rest))
    return cells
