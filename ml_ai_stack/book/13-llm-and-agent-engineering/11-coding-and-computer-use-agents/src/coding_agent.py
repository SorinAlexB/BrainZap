"""A tiny coding agent: edit a function until its tests pass.

The "LLM" here is a deterministic stand-in, NOT a language model. It proposes
small edits (search/replace pairs) produced by mutation rules a programmer
would try first: flip a comparison, shift a range bound, change a constant by
one, swap + and -. A real model proposes much better edits, guided by the
failure messages; the loop around it (run tests, show failures, apply an edit,
keep it only if it helps, stop on success or budget) is the same.
"""
from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass, field
from typing import Callable, Iterator

from code_sandbox import TestReport, run_tests


@dataclass(frozen=True)
class Edit:
    """Replace the text `old`, which starts at character `start`, with `new`."""
    start: int
    old: str
    new: str
    reason: str = ""

    def apply(self, source: str) -> str:
        if source[self.start:self.start + len(self.old)] != self.old:
            raise ValueError(f"{self.old!r} not found at {self.start}")
        return source[:self.start] + self.new + source[self.start + len(self.old):]


# Operator flips a programmer tries first. Each match in the source becomes
# one candidate edit.
MUTATIONS = [
    (" < ", " <= "), (" <= ", " < "), (" > ", " >= "), (" >= ", " > "),
    (" == ", " != "), (" != ", " == "), (" + ", " - "), (" - ", " + "),
    (" and ", " or "), (" or ", " and "),
]


def _string_spans(source: str) -> list[tuple[int, int]]:
    """Character spans of string literals and comments, which we never mutate."""
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    spans = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in (tokenize.STRING, tokenize.COMMENT):
                (r0, c0), (r1, c1) = tok.start, tok.end
                spans.append((offsets[r0 - 1] + c0, offsets[r1 - 1] + c1))
    except (tokenize.TokenError, SyntaxError):
        pass
    return spans


def _line_of(source: str, pos: int) -> int:
    return source.count("\n", 0, pos) + 1


def candidate_edits(source: str) -> Iterator[Edit]:
    """All single mutations of `source`, in a fixed order: operator flips,
    then range(a, b) -> range(a, b +/- 1), then integer literals +/- 1.
    Text inside strings and comments is left alone."""
    spans = _string_spans(source)

    def code(m: re.Match) -> bool:
        return not any(a <= m.start() < b for a, b in spans)

    for old, new in MUTATIONS:
        for m in filter(code, re.finditer(re.escape(old), source)):
            yield Edit(m.start(), old, new,
                       f"line {_line_of(source, m.start())}: '{old.strip()}' -> '{new.strip()}'")
    for m in filter(code, re.finditer(r"(?<![\w.])range\(([^()]*?), ([^()]*?)\)", source)):
        for delta in (" + 1", " - 1"):
            yield Edit(m.start(), m.group(0), f"range({m.group(1)}, {m.group(2)}{delta})",
                       f"line {_line_of(source, m.start())}: range end{delta}")
    for m in filter(code, re.finditer(r"(?<![\w.])\d+(?![\w.])", source)):
        n = int(m.group(0))
        for v in (n + 1, n - 1):
            if v >= 0:
                yield Edit(m.start(), m.group(0), str(v),
                           f"line {_line_of(source, m.start())}: constant {n} -> {v}")


class FakeCodingLLM:
    """Deterministic stand-in for a coding model.

    `propose(source, failures)` returns the next untried edit for this source,
    or None when it has run out of ideas. It records the failure text it was
    shown (a real model would read it); this one only uses its mutation list.
    """

    def __init__(self):
        self.tried: set[tuple[str, Edit]] = set()
        self.prompts: list[str] = []

    def propose(self, source: str, failures: str) -> Edit | None:
        self.prompts.append(f"SOURCE:\n{source}\nFAILURES:\n{failures}")
        for edit in candidate_edits(source):
            if (source, edit) in self.tried:
                continue
            self.tried.add((source, edit))
            return edit
        return None


@dataclass
class AgentRun:
    source: str
    report: TestReport
    steps: list[dict] = field(default_factory=list)
    stopped_because: str = ""


def fix_until_green(source: str, tests: list[str], llm: FakeCodingLLM | None = None,
                    max_steps: int = 50,
                    run: Callable[[str, list[str]], TestReport] = run_tests) -> AgentRun:
    """Greedy repair loop.

    1. Run the tests in the sandbox.
    2. If all pass, stop. Otherwise show the failures to the model.
    3. Apply its proposed edit and re-run. Keep the edit only if strictly more
       tests pass; otherwise revert. (A real agent would also commit, branch,
       or ask for help; the budget stops it from looping forever.)
    """
    llm = llm or FakeCodingLLM()
    report = run(source, tests)
    out = AgentRun(source, report)
    for step in range(1, max_steps + 1):
        if out.report.all_passed:
            out.stopped_because = "all tests pass"
            return out
        edit = llm.propose(out.source, out.report.failures_text())
        if edit is None:
            out.stopped_because = "model has no more ideas"
            return out
        new_source = edit.apply(out.source)
        new_report = run(new_source, tests)
        kept = new_report.passed > out.report.passed and new_report.crashed is None
        out.steps.append({"step": step, "edit": edit.reason, "passed": new_report.passed,
                          "kept": kept})
        if kept:
            out.source, out.report = new_source, new_report
    out.stopped_because = "all tests pass" if out.report.all_passed else "step budget used up"
    return out


def cheating_llm_patch(function_name: str, visible_tests: list[str]) -> str:
    """What a reward-hacking agent might write: special-case the visible tests.
    Used to show why hidden tests matter."""
    lines = [f"def {function_name}(*args):", "    table = {"]
    for t in visible_tests:
        m = re.fullmatch(rf"{function_name}\((.*)\) == (.+)", t)
        if m:
            lines.append(f"        repr(({m.group(1)},)): {m.group(2)},")
    lines += ["    }", "    return table.get(repr(args), 0)", ""]
    return "\n".join(lines)
