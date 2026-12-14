"""Column-level lineage: a DataFrame wrapper that remembers where each derived column came from (chapter 14.10, step 7)."""
from __future__ import annotations

from typing import Callable

import pandas as pd


class TrackedFrame:
    """Every column is either RAW (it came in from a source) or derived from named columns by a named operation."""

    def __init__(self, raw: pd.DataFrame):
        self.df = raw.copy()
        self.lineage: dict[str, dict] = {c: {"sources": [], "op": "raw"} for c in raw.columns}

    def derive(self, name: str, sources: list[str], op: str, fn: Callable[..., pd.Series]) -> "TrackedFrame":
        missing = [s for s in sources if s not in self.df.columns]
        if missing:
            raise KeyError(f"unknown source columns {missing}")
        if name in self.lineage:
            raise ValueError(f"column {name!r} already exists; lineage entries are not overwritten")
        self.df[name] = fn(*[self.df[s] for s in sources])
        self.lineage[name] = {"sources": list(sources), "op": op}
        return self

    def depends_on(self, column: str) -> set[str]:
        """Backward: the RAW columns a column ultimately depends on (itself, if raw)."""
        if column not in self.lineage:
            raise KeyError(column)
        node = self.lineage[column]
        if not node["sources"]:
            return {column}
        out: set[str] = set()
        for s in node["sources"]:
            out |= self.depends_on(s)
        return out

    def used_by(self, column: str) -> set[str]:
        """Forward: every derived column that uses `column`, directly or through other derived columns."""
        if column not in self.lineage:
            raise KeyError(column)
        direct = {c for c, n in self.lineage.items() if column in n["sources"]}
        out = set(direct)
        for c in direct:
            out |= self.used_by(c)
        return out

    def explain(self, column: str) -> str:
        n = self.lineage[column]
        return f"{column} = {n['op']}({', '.join(n['sources'])})" if n["sources"] else f"{column} (raw)"
