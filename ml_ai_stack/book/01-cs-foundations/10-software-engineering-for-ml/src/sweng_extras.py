"""A task runner, an AST linter, line coverage and logging setup, from scratch.

Chapter 1.10, Steps 8b to 12. Each is a small version of a standard tool (make,
flake8 or ruff, coverage.py, the logging module's configuration) that shows
what the real tool checks.
"""
from __future__ import annotations

import ast
import builtins
import io
import json
import logging
import sys
import types
from collections.abc import Callable

# ---------------------------------------------------------------------------
# A task runner (what a Makefile does)
# ---------------------------------------------------------------------------

Tasks = dict[str, tuple[list[str], Callable[[], None]]]


def run_tasks(tasks: Tasks, target: str, ran: list[str] | None = None) -> list[str]:
    """Run `target` after its dependencies, each task at most once.

    `tasks` maps a name to (dependency names, function). Returns the names in the
    order they ran. Unknown names and dependency cycles raise ValueError.
    """
    ran = [] if ran is None else ran
    visiting: list[str] = []

    def visit(name: str) -> None:
        if name in ran:
            return
        if name not in tasks:
            raise ValueError(f"unknown task: {name}")
        if name in visiting:
            raise ValueError("dependency cycle: " + " -> ".join(visiting + [name]))
        visiting.append(name)
        deps, func = tasks[name]
        for dep in deps:
            visit(dep)
        visiting.pop()
        func()
        ran.append(name)

    visit(target)
    return ran


# ---------------------------------------------------------------------------
# A linter built on the ast module
# ---------------------------------------------------------------------------

BUILTIN_NAMES = frozenset(dir(builtins)) | {"__name__", "__file__", "__doc__"}


def _bound_names(tree: ast.AST) -> set[str]:
    """Every name that some statement or expression in the tree binds."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, ast.MatchAs) and node.name:
            bound.add(node.name)
    return bound


def lint_source(source: str) -> list[tuple[int, str, str]]:
    """Report (line, code, message) for undefined names and unused imports.

    Codes follow flake8: F821 undefined name, F401 imported but unused. The check
    is deliberately coarse: a name counts as defined if it is bound anywhere in
    the file, so it ignores scopes and the order of statements.
    """
    tree = ast.parse(source)
    bound = _bound_names(tree) | BUILTIN_NAMES
    findings: list[tuple[int, str, str]] = []
    loaded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
            if node.id not in bound:
                findings.append((node.lineno, "F821", f"undefined name '{node.id}'"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if name != "*" and name not in loaded:
                    findings.append((node.lineno, "F401", f"'{alias.name}' imported but unused"))
    return sorted(findings)


# ---------------------------------------------------------------------------
# Line coverage with sys.settrace
# ---------------------------------------------------------------------------


def executable_lines(code: types.CodeType) -> set[int]:
    """Line numbers that hold at least one instruction, in `code` and its nested code."""
    lines = {ln for _, _, ln in code.co_lines() if ln}
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            lines |= executable_lines(const)
    return lines


class LineCoverage:
    """Record which lines (and line-to-line jumps) of one file run while active."""

    def __init__(self, filename: str):
        self.filename = filename
        self.lines: set[int] = set()
        self.arcs: set[tuple[int, int]] = set()
        self._last: dict[int, int] = {}

    def _trace(self, frame, event, arg):
        if frame.f_code.co_filename != self.filename:
            return None
        if event == "call":
            self._last[id(frame)] = 0
        elif event == "line":
            self.lines.add(frame.f_lineno)
            self.arcs.add((self._last.get(id(frame), 0), frame.f_lineno))
            self._last[id(frame)] = frame.f_lineno
        elif event == "return":
            self._last.pop(id(frame), None)
        return self._trace

    def __enter__(self) -> "LineCoverage":
        self._old = sys.gettrace()
        sys.settrace(self._trace)
        return self

    def __exit__(self, *exc) -> None:
        sys.settrace(self._old)


def coverage_report(source: str, filename: str, run: Callable[[dict], None]) -> dict:
    """Execute `source` as a module, call `run(namespace)` to exercise it, and report coverage."""
    code = compile(source, filename, "exec")
    namespace: dict = {"__name__": "covered"}
    with LineCoverage(filename) as cov:
        exec(code, namespace)
        run(namespace)
    wanted = executable_lines(code)
    hit = cov.lines & wanted
    return {"covered": sorted(hit), "missed": sorted(wanted - hit), "total": len(wanted),
            "percent": 100.0 * len(hit) / len(wanted), "arcs": sorted(cov.arcs)}


# ---------------------------------------------------------------------------
# Logging: two handlers, a noisy library, structured lines
# ---------------------------------------------------------------------------


def configure_logging(console: io.TextIOBase, logfile: io.TextIOBase) -> list[logging.Handler]:
    """Set up the root logger with a short console handler (INFO) and a detailed one (DEBUG).

    Returns the two handlers so the caller can remove them again.
    """
    to_console = logging.StreamHandler(console)
    to_console.setLevel(logging.INFO)
    to_console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    to_file = logging.StreamHandler(logfile)
    to_file.setLevel(logging.DEBUG)
    to_file.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for h in (to_console, to_file):
        root.addHandler(h)
    return [to_console, to_file]


def remove_handlers(handlers: list[logging.Handler]) -> None:
    root = logging.getLogger()
    for h in handlers:
        root.removeHandler(h)


class JsonFormatter(logging.Formatter):
    """One JSON object per record: easy to filter by field with any tool."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"level": record.levelname, "logger": record.name, "message": record.getMessage()}
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info).splitlines()[-1]
        return json.dumps(entry, sort_keys=True)
