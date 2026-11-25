"""Run every runnable ```python block of one or more README.md files.

Blocks in one file run in order in a single namespace, so later blocks can use
names defined earlier, exactly like a notebook. Each file runs in its own
subprocess, with the chapter folder as working directory and the chapter's
src/ on the import path. A block whose first line is `# no-run` is skipped.

Usage: python tools/run_markdown.py [README.md ...]   (default: every chapter)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bookutil import ROOT, SINGLE_THREAD_ENV, blocks, chapters  # noqa: E402

RUNNER = r"""
import json, sys, traceback, os
os.environ.setdefault("MPLBACKEND", "Agg")
data = json.loads(sys.stdin.read())
sys.path.insert(0, data["src"])
ns = {"__name__": "__main__"}
for b in data["blocks"]:
    try:
        exec(compile(b["code"], f"{data['file']}:block@line{b['line']}", "exec"), ns)
    except Exception:
        print(f"FAILED block at line {b['line']} of {data['file']}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
"""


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
    return True


def main(argv: list[str]) -> int:
    files = [Path(a).resolve() for a in argv] or [c / "README.md" for c in chapters()]
    bad = [f for f in files if not run_file(f)]
    print(f"run_markdown: {len(files) - len(bad)}/{len(files)} files ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
