"""Run untrusted Python in a child process with a timeout and resource limits.

This is a *damage limiter*, not a security boundary. A separate process,
a wall-clock timeout, CPU/memory limits, an empty temporary working directory,
isolated mode (-I) and a stripped environment stop accidents: infinite loops,
runaway memory, stray files, leaked API keys in environment variables. They do
not stop a determined attacker, who can still read any file your user can read
and open network connections. For real isolation run the code in a container
or micro-VM with no network (see the chapter).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

try:                     # POSIX only; on Windows only the timeout applies
    import resource
except ImportError:      # pragma: no cover
    resource = None


@dataclass
class RunResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    seconds: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def _limits(cpu_seconds: int, memory_mb: int):
    def apply():
        if resource is None:
            return
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))       # no core dumps
    return apply


def run_python(code: str, timeout: float = 5.0, cpu_seconds: int = 5,
               memory_mb: int = 512, files: dict[str, str] | None = None) -> RunResult:
    """Run `code` as a script in a fresh interpreter inside a temporary folder.

    `files` are extra files written next to the script (for example the module
    under test). The folder is deleted afterwards. The child starts its own
    process group so a timeout kills it and anything it spawned.
    """
    with tempfile.TemporaryDirectory(prefix="sandbox-") as tmp:
        for name, text in (files or {}).items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(text)
        script = os.path.join(tmp, "main.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(code)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}  # no secrets
        # -I would also drop the script's folder from sys.path, so we use
        # -E -s (ignore PYTHON* variables and user site-packages) instead.
        cmd = [sys.executable, "-E", "-s", script]
        kwargs = {}
        if os.name == "posix":
            kwargs = {"preexec_fn": _limits(cpu_seconds, memory_mb), "start_new_session": True}
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, **kwargs)
        try:
            out, err = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:                                            # pragma: no cover
                proc.kill()
            out, err = proc.communicate()
            timed_out = True
        return RunResult(proc.returncode, out, err, timed_out, time.perf_counter() - t0)


HARNESS = r'''
import json, traceback
results = []
from solution import *
TESTS = {tests!r}
for i, expr in enumerate(TESTS):
    try:
        ok = bool(eval(expr))
        results.append({{"test": expr, "passed": ok, "error": None if ok else "assertion false"}})
    except Exception as e:
        results.append({{"test": expr, "passed": False, "error": f"{{type(e).__name__}}: {{e}}"}})
print("RESULTS " + json.dumps(results))
'''


@dataclass
class TestReport:
    passed: int
    total: int
    results: list[dict]
    crashed: str | None = None          # import error, timeout, ...

    @property
    def all_passed(self) -> bool:
        return self.crashed is None and self.passed == self.total

    def failures_text(self) -> str:
        """What an agent is shown: the failing tests and their errors."""
        if self.crashed:
            return f"crashed: {self.crashed}"
        return "\n".join(f"FAIL {r['test']}  ({r['error']})" for r in self.results if not r["passed"])


def run_tests(solution_source: str, tests: list[str], timeout: float = 5.0) -> TestReport:
    """Run boolean test expressions against `solution_source` in the sandbox."""
    res = run_python(HARNESS.format(tests=tests), timeout=timeout,
                     files={"solution.py": solution_source})
    if res.timed_out:
        return TestReport(0, len(tests), [], crashed=f"timeout after {timeout} s")
    line = next((l for l in res.stdout.splitlines() if l.startswith("RESULTS ")), None)
    if line is None:
        last = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "no output"
        return TestReport(0, len(tests), [], crashed=last)
    results = json.loads(line[len("RESULTS "):])
    return TestReport(sum(r["passed"] for r in results), len(tests), results)
