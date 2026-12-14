"""Reference solutions for the chapter 13.11 exercises.

Exercise 5 (written). User-uploaded notebooks in a multi-tenant product are
untrusted code from untrusted people, so process limits are not enough. Run
each session in its own container or, better, micro-VM (gVisor or Firecracker
class isolation, because containers share the host kernel), with: no network
by default (or an egress allowlist), CPU/memory/disk/pids quotas and a wall-
clock limit, a fresh file system per session with only that user's files
mounted, no cloud credentials or service-account tokens inside, and the VM
destroyed afterwards. Log what ran. The agent's tools talk to this sandbox
through a narrow API, never through the host shell.
"""
from __future__ import annotations

import itertools
import math

from code_sandbox import RunResult, TestReport, run_tests
from coding_agent import AgentRun, candidate_edits, fix_until_green


def classify_run(r: RunResult) -> str:
    """Exercise 1: 'ok', 'timeout', 'killed' (signal), or 'error' (non-zero exit)."""
    if r.timed_out:
        return "timeout"
    if r.returncode is not None and r.returncode < 0:
        return "killed"
    return "ok" if r.returncode == 0 else "error"


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exercise 2: unbiased pass@k (Chen et al. 2021) from n samples, c correct."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("need 0 <= c <= n and 1 <= k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def naive_pass_at_k(n: int, c: int, k: int) -> float:
    """The plug-in estimate 1 - (1 - c/n)^k, biased for small n."""
    return 1.0 - (1.0 - c / n) ** k


def grade_patch(before: str, after: str, tests: list[str]) -> dict[str, list[str]]:
    """Exercise 3: SWE-bench style grading of a patch on one test list."""
    b = {r["test"]: r["passed"] for r in run_tests(before, tests).results}
    a = {r["test"]: r["passed"] for r in run_tests(after, tests).results}
    out = {"FAIL_TO_PASS": [], "PASS_TO_PASS": [], "PASS_TO_FAIL": [], "FAIL_TO_FAIL": []}
    for t in tests:
        key = ("PASS" if b.get(t, False) else "FAIL") + "_TO_" + ("PASS" if a.get(t, False) else "FAIL")
        out[key].append(t)
    return out


def fix_with_pairs(source: str, tests: list[str], max_steps: int = 50) -> AgentRun:
    """Exercise 4: greedy repair, then, if stuck, try every pair of edits."""
    run = fix_until_green(source, tests, max_steps=max_steps)
    if run.report.all_passed:
        return run
    edits = list(candidate_edits(run.source))
    for e1, e2 in itertools.combinations(edits, 2):
        # apply the later edit first so the earlier position stays valid
        first, second = (e1, e2) if e1.start > e2.start else (e2, e1)
        if first.start < second.start + len(second.old):
            continue                              # overlapping edits
        try:
            candidate = second.apply(first.apply(run.source))
        except ValueError:
            continue
        rep: TestReport = run_tests(candidate, tests)
        run.steps.append({"step": len(run.steps) + 1, "edit": f"{e1.reason} + {e2.reason}",
                          "passed": rep.passed, "kept": rep.passed > run.report.passed})
        if rep.passed > run.report.passed:
            run.source, run.report = candidate, rep
            if rep.all_passed:
                run.stopped_because = "all tests pass (pair search)"
                return run
    run.stopped_because = "stuck even with pairs"
    return run
