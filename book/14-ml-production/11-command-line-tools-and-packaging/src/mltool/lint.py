"""A dataset linter: structural problems in a CSV file that silently break pipelines.

Checks (each returns structured findings):
  all_null          a column whose every value is empty or a null marker
  unnamed_column    an empty header or 'Unnamed: N' (usually an index written by to_csv)
  embedded_newline  a field containing a carriage return or line feed
  duplicate_header  two columns with the same name
  mixed_types       a column mixing numbers and text
"""
from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path

NULL_MARKERS = {"", "na", "n/a", "nan", "null", "none"}
UNNAMED = re.compile(r"^Unnamed: \d+$")


@dataclass(frozen=True)
class Finding:
    level: str          # "error" or "warning"
    check: str
    message: str
    row: int | None = None        # 0-based data row (the header is not counted)
    column: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_MARKERS


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def lint_rows(header: list[str], rows: list[list[str]]) -> list[Finding]:
    """Lint a parsed table. `rows` are lists of strings."""
    out: list[Finding] = []
    seen: dict[str, int] = {}
    for i, name in enumerate(header):
        if name in seen and name != "":
            out.append(Finding("error", "duplicate_header", f"column name {name!r} appears at positions {seen[name]} and {i}", None, name))
        seen.setdefault(name, i)
        if name == "" or UNNAMED.match(name):
            label = "empty column name" if name == "" else f"column {name!r}"
            out.append(Finding("warning", "unnamed_column", f"{label} at position {i}: probably an index written by to_csv", None, name))
    for j, name in enumerate(header):
        col = [r[j] if j < len(r) else "" for r in rows]
        values = [v for v in col if not _is_null(v)]
        if rows and not values:
            out.append(Finding("error", "all_null", f"column {name!r} has no values", None, name))
        elif values:
            numeric = sum(_is_number(v) for v in values)
            if 0 < numeric < len(values):
                out.append(Finding("error", "mixed_types", f"column {name!r}: {numeric} numbers and {len(values) - numeric} text values", None, name))
        for i, v in enumerate(col):
            if "\r" in v or "\n" in v:
                out.append(Finding("error", "embedded_newline", f"row {i}, column {name!r}: field contains a line break", i, name))
    return out


def lint_csv(path: str | Path) -> list[Finding]:
    """Parse a CSV file (keeping line breaks inside quoted fields) and lint it."""
    with Path(path).open(newline="") as f:
        table = list(csv.reader(f))
    if not table:
        return [Finding("error", "empty_file", "the file is empty")]
    return lint_rows(table[0], table[1:])
