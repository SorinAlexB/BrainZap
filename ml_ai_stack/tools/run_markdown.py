"""Run every runnable ```python block of one or more README.md files.

It also checks pasted outputs: when a python block is followed by a ```text
block, either directly or after one line starting "Expected output", "Typical
output" or "Output", the text must equal what the block printed (trailing
spaces ignored). Numbers are not compared on a
line that ends with "(varies)"; if the "Expected output" line says values
vary and no line is marked that way, numbers are not compared in that block.
When it says "first line" or "first N lines", only that many lines are compared.

Digits are compared exactly only on an Intel CPU with AVX-512, the kind the outputs
were produced on. PyTorch, NumPy and BLAS pick different routines on CPUs without
AVX-512 and on AMD CPUs (OpenBLAS and oneDNN have kernels per vendor), so
the last digits differ, and in training runs that amplify them so can the words a
model samples or the verdict an experiment reaches. On such a CPU every block
still runs and must print as many lines as its pasted output, but the lines
themselves are not compared. --exact-digits or --loose-digits overrides.

--outputs-advisory (what CI uses) still runs every block and fails on any error,
but only reports output mismatches instead of failing on them.

Blocks in one file run in order in a single namespace, so later blocks can use
names defined earlier, exactly like a notebook. Each file runs in its own
subprocess, with the chapter folder as working directory and the chapter's
src/ on the import path. A block whose first line is `# no-run` is skipped.

Usage: python tools/run_markdown.py [--exact-digits | --loose-digits] [--outputs-advisory] [README.md ...]
       (default: every chapter)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bookutil import ROOT, SINGLE_THREAD_ENV, blocks, chapters  # noqa: E402

RUNNER = r"""
import json, sys, traceback, os, io, contextlib
os.environ.setdefault("MPLBACKEND", "Agg")
data = json.loads(sys.stdin.read())
sys.path.insert(0, data["src"])
ns = {"__name__": "__main__"}
outs = {}
for b in data["blocks"]:
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(b["code"], f"{data['file']}:block@line{b['line']}", "exec"), ns)
    except Exception:
        print(f"FAILED block at line {b['line']} of {data['file']}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
    outs[b["line"]] = buf.getvalue()
sys.__stdout__.write(json.dumps(outs))
"""

NUM = re.compile(r"[-+]?(?:\d[\d,_]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
VARY = re.compile(r"\bvar(?:y|ies|ying)\b", re.I)
VARY_LINE = re.compile(r"\([^()]*\bvar(?:y|ies|ying)\b[^()]*\)\s*$", re.I)
LABEL = re.compile(r"(?:expected |typical )?output\b", re.I)
PREFIX = re.compile(r"\bfirst (?:line|\w+ lines)\b", re.I)


def expectations(text: str) -> dict[int, tuple[str, bool, int]]:
    """Map a python block's line to (expected text, numbers vary?, text block line)."""
    out = {}
    bl = blocks(text)
    for a, b in zip(bl, bl[1:]):
        if not a.runnable or b.lang != "text":
            continue
        start = text.index("\n", sum(len(l) + 1 for l in text.splitlines()[:a.line - 1]))
        between = text[text.find("```", start + 1) + 3:]
        between = between[:between.find("```")].strip() if "```" in between else ""
        if between and not LABEL.match(between):
            continue
        marked = any(VARY_LINE.search(l) for l in b.code.splitlines())
        out[a.line] = (b.code, bool(VARY.search(between)) and not marked, b.line,
                       bool(PREFIX.search(between)))
    return out


def norm(s: str, vary_all: bool) -> list[str]:
    lines = [l.rstrip() for l in s.strip("\n").splitlines()]
    res = []
    for l in lines:
        if vary_all or VARY_LINE.search(l):
            l = NUM.sub("#", l)
        res.append(l)
    return res


def reference_cpu() -> bool:
    """True on a CPU that takes the same math routines the pasted outputs came from:
    Intel with AVX-512. GitHub's runners are a mix of these and AMD EPYC machines."""
    try:
        info = Path("/proc/cpuinfo").read_text()
    except OSError:          # not Linux: we cannot tell, so do not demand exact digits
        return False
    return "GenuineIntel" in info and " avx512f" in info


EXACT_DIGITS = True
ADVISORY = False          # report output mismatches without failing on them


def loose(lines: list[str]) -> list[str]:
    return [f"<line {i + 1}>" for i in range(len(lines))]


def run_file(readme: Path) -> bool:
    text = readme.read_text(encoding="utf-8")
    bl = [b for b in blocks(text) if b.runnable]
    if not bl:
        return True
    payload = json.dumps({
        "file": str(readme.relative_to(ROOT)),
        "src": str(readme.parent / "src"),
        "blocks": [{"code": b.code, "line": b.line} for b in bl],
    })
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0", **SINGLE_THREAD_ENV)
    r = subprocess.run([sys.executable, "-c", RUNNER], input=payload, text=True,
                       cwd=readme.parent, capture_output=True, env=env, timeout=900)
    if r.returncode != 0:
        print(r.stderr[-4000:])
        return False
    got = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
    ok = True
    for line, (want, vary, tline, prefix) in expectations(text).items():
        have = got.get(str(line), "")
        w = norm(want, vary)
        h = [NUM.sub("#", l) if (vary or (i < len(w) and VARY_LINE.search(want.strip("\n").splitlines()[i]))) else l
             for i, l in enumerate(norm(have, False))]
        if prefix:
            h = h[:len(w)]
        if not EXACT_DIGITS:
            w, h = loose(w), loose(h)
        if w != h:
            ok = ok and ADVISORY
            print(f"{'NOTE: output differs' if ADVISORY else 'OUTPUT MISMATCH'} {readme.relative_to(ROOT)}:{tline} (block at line {line})")
            for i in range(max(len(w), len(h))):
                a = w[i] if i < len(w) else "<missing>"
                b = h[i] if i < len(h) else "<missing>"
                if a != b:
                    print(f"  expected: {a}\n  printed : {b}")
                    break
    return ok


def main(argv: list[str]) -> int:
    global EXACT_DIGITS, ADVISORY
    ADVISORY = "--outputs-advisory" in argv
    EXACT_DIGITS = ("--exact-digits" in argv or reference_cpu()) and "--loose-digits" not in argv
    if not EXACT_DIGITS:
        print("run_markdown: not an Intel CPU with AVX-512, so pasted outputs are checked for "
              "line count only (every block still runs)")
    argv = [a for a in argv if not a.startswith("--")]
    files = [Path(a).resolve() for a in argv] or [c / "README.md" for c in chapters()]
    bad = [f for f in files if not run_file(f)]
    print(f"run_markdown: {len(files) - len(bad)}/{len(files)} files ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
