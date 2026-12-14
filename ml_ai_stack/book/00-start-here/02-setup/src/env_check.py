"""Check that this machine matches the book's environment (chapter 0.2).

Run from the repository root:

    python book/00-start-here/02-setup/src/env_check.py

It prints the Python version and, for every package pinned in requirements.txt,
the version you have installed.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

MIN_PYTHON = (3, 13)
REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class Row:
    """One line of the report."""

    name: str
    wanted: str
    found: str | None
    status: str  # "ok", "missing" or "different"


def parse_requirements(text: str) -> dict[str, str]:
    """Map package name to pinned version for every `name==version` line.

    Blank lines and comments (from `#` to the end of the line) are ignored.
    """
    pins: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "==" not in line:
            raise ValueError(f"expected 'name==version', got {raw!r}")
        name, version = (part.strip() for part in line.split("==", 1))
        pins[name] = version
    return pins


def public_version(version: str) -> str:
    """Drop a local label: '2.15.0+cpu' -> '2.15.0'.

    pip treats `torch==2.15.0` as satisfied by `2.15.0+cpu` (PEP 440), so we do too.
    """
    return version.split("+", 1)[0]


def installed_version(name: str) -> str | None:
    """The installed version of a distribution, or None if it is not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_python(version_info: tuple[int, ...] = tuple(sys.version_info[:3]),
                 minimum: tuple[int, int] = MIN_PYTHON) -> tuple[bool, str]:
    """(is the version new enough, version as text)."""
    return tuple(version_info[:2]) >= minimum, ".".join(map(str, version_info[:3]))


def check_requirements(pins: dict[str, str], lookup=installed_version) -> list[Row]:
    """Compare every pin with what is installed. `lookup` maps name to version."""
    rows = []
    for name, wanted in pins.items():
        found = lookup(name)
        if found is None:
            status = "missing"
        elif public_version(found) == wanted:
            status = "ok"
        else:
            status = "different"
        rows.append(Row(name, wanted, found, status))
    return rows


def report(rows: list[Row]) -> str:
    """A fixed-width table, one package per line."""
    width = max([len(r.name) for r in rows] + [7])
    lines = [f"{'package':<{width}}  {'wanted':<10}  {'found':<14}  status"]
    for r in rows:
        lines.append(f"{r.name:<{width}}  {r.wanted:<10}  {r.found or '-':<14}  {r.status}")
    return "\n".join(lines)


def main() -> int:
    ok, version = check_python()
    print(f"Python {version} ({'ok' if ok else 'need 3.13 or newer'}) at {sys.executable}")
    pins = parse_requirements((REPO_ROOT / "requirements.txt").read_text(encoding="utf-8"))
    rows = check_requirements(pins)
    print(report(rows))
    bad = [r for r in rows if r.status != "ok"]
    if bad or not ok:
        print(f"\n{len(bad)} package(s) need attention: run  python -m pip install -r requirements.txt")
        return 1
    print("\nEverything matches requirements.txt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
